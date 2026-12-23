import numpy as np
import torch

from lib.test.tracker.template_pool import (
    TemplateAggregationConfig,
    TemplatePool,
    TemplatePoolConfig,
)
from lib.test.tracker.tri_state import (
    STATE_INVALID,
    STATE_NIR,
    STATE_RGB,
)


def _score_to_float(score):
    return float(score.detach().max().item()) if torch.is_tensor(score) else float(score)


def build_template_pool(pool_cfg):
    if not getattr(pool_cfg, "ENABLE", False):
        return None

    agg_cfg = getattr(pool_cfg, "AGGREGATION", None)
    aggregation = TemplateAggregationConfig(
        enabled=bool(getattr(agg_cfg, "ENABLE", False)) if agg_cfg is not None else False,
        state_bias=float(getattr(agg_cfg, "STATE_BIAS", 0.3)) if agg_cfg is not None else 0.3,
        use_state_prob_bias=bool(getattr(agg_cfg, "USE_STATE_PROB", False)) if agg_cfg is not None else False,
        min_dynamic=int(getattr(agg_cfg, "MIN_DYNAMIC", 1)) if agg_cfg is not None else 1,
    )
    return TemplatePool(TemplatePoolConfig(
        enabled=True,
        size=int(getattr(pool_cfg, "SIZE", 8)),
        max_age=int(getattr(pool_cfg, "MAX_AGE", 300)),
        max_age_hard=int(getattr(pool_cfg, "MAX_AGE_HARD", 0)),
        w_score=float(getattr(pool_cfg, "W_SCORE", 1.0)),
        w_age=float(getattr(pool_cfg, "W_AGE", 0.30)),
        use_valid_weight_for_update=bool(getattr(pool_cfg, "USE_VALID_WEIGHT_FOR_UPDATE", False)),
        visual_template_threshold=float(getattr(pool_cfg, "VISUAL_TEMPLATE_THRESHOLD", 0.0)),
        diversity_similarity_threshold=float(getattr(pool_cfg, "DIVERSITY_SIMILARITY_THRESHOLD", 1.01)),
        aggregation=aggregation,
    ))


class TriStateTemplatePool:
    """State-guided template-pool manager used during online tracking."""

    def __init__(self, cfg, update_intervals=25, update_threshold=0.7):
        pool_cfg = cfg.TEST.TEMPLATE_POOL
        self.template_pool = build_template_pool(pool_cfg)
        self.use_template_pool = self.template_pool is not None
        self.template_pool_update_on_state_change = (
            bool(getattr(pool_cfg, "UPDATE_ON_STATE_CHANGE", False)) if self.use_template_pool else False
        )
        self.template_pool_update_on_interval = (
            bool(getattr(pool_cfg, "UPDATE_ON_INTERVAL", True)) if self.use_template_pool else False
        )
        self.template_pool_state_stable_frames = (
            max(1, int(getattr(pool_cfg, "STATE_STABLE_FRAMES", 1))) if self.use_template_pool else 1
        )
        self.template_pool_state_switch_cooldown = (
            max(0, int(getattr(pool_cfg, "STATE_SWITCH_COOLDOWN", 0))) if self.use_template_pool else 0
        )
        self.template_pool_initialize_dynamic_with_static = (
            bool(getattr(pool_cfg, "INITIALIZE_DYNAMIC_POOLS_WITH_STATIC", False)) if self.use_template_pool else False
        )
        self.template_pool_use_valid_weight_for_update = (
            bool(getattr(pool_cfg, "USE_VALID_WEIGHT_FOR_UPDATE", False)) if self.use_template_pool else False
        )
        self.template_pool_use_state_confidence_for_update = (
            bool(getattr(pool_cfg, "USE_STATE_CONFIDENCE_FOR_UPDATE", False)) if self.use_template_pool else False
        )
        self.template_pool_state_confidence_threshold = (
            float(getattr(pool_cfg, "STATE_CONFIDENCE_THRESHOLD", 0.0)) if self.use_template_pool else 0.0
        )
        self.template_pool_invalid_prob_threshold = (
            float(getattr(pool_cfg, "INVALID_PROB_THRESHOLD", 1.0)) if self.use_template_pool else 1.0
        )
        self.update_intervals = update_intervals
        self.update_threshold = update_threshold

        temporal_cfg = getattr(getattr(cfg, "MODEL", None), "TRIRTP", None)
        self.use_joint_state = bool(
            self.use_template_pool
            and getattr(temporal_cfg, "JOINT_STATE_ENABLE", False)
        )
        self.use_tri_state = self.use_joint_state

        self.pool_rgb = None
        self.pool_nir = None
        self.use_dual_pool = False
        if self.use_template_pool and self.use_tri_state:
            pool_config = self.template_pool.config
            self.pool_rgb = TemplatePool(pool_config)
            self.pool_nir = TemplatePool(pool_config)
            self.use_dual_pool = True

        self.reset_state()

    def reset_state(self):
        self.last_template_update_state = None
        self.prev_state = STATE_RGB
        self.raw_state = STATE_RGB
        self.last_raw_state = STATE_RGB
        self.state_stable_count = self.template_pool_state_stable_frames
        self.state_switch_stable_count = None
        self.prev_valid_weight = 1.0
        self.prev_state_prob = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    def state_probability_stats(self):
        state_prob = np.asarray(
            getattr(self, "prev_state_prob", np.array([1.0, 0.0, 0.0], dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1)
        rgb_prob = float(state_prob[STATE_RGB]) if state_prob.size > STATE_RGB else 0.0
        nir_prob = float(state_prob[STATE_NIR]) if state_prob.size > STATE_NIR else 0.0
        invalid_prob = float(state_prob[STATE_INVALID]) if state_prob.size > STATE_INVALID else 0.0
        return max(rgb_prob, nir_prob), invalid_prob

    def initialize(self, template, template_anno):
        if not self.use_template_pool:
            return None

        self.reset_state()
        self.initialize_pool(self.template_pool, template, template_anno)
        if self.use_dual_pool:
            self.initialize_pool(self.pool_rgb, template, template_anno)
            self.initialize_pool(self.pool_nir, template, template_anno)
        return self.refresh_templates(frame_id=0)

    def initialize_pool(self, pool, template, template_anno):
        pool.initialize(template, template_anno)
        if not bool(getattr(self, "template_pool_initialize_dynamic_with_static", True)):
            pool.pool = []

    def active_pool(self):
        if self.use_dual_pool and self.prev_state == STATE_NIR:
            return self.pool_nir
        return self.pool_rgb if self.use_dual_pool else self.template_pool

    def update_joint_state_prob(self, probability):
        if not self.use_joint_state:
            return None
        if torch.is_tensor(probability):
            probability = probability.detach().float().cpu().numpy()
        probability = np.asarray(probability, dtype=np.float32)
        if probability.ndim > 1:
            probability = probability.mean(axis=0)
        probability = probability.reshape(-1)[:3]
        if probability.size != 3:
            raise ValueError("Joint state probability must contain three states")
        probability = np.clip(probability, 0.0, None)
        total = float(probability.sum())
        if total <= 0.0:
            raise ValueError("Joint state probability must have positive mass")
        probability = probability / total
        state = int(probability.argmax())
        self.raw_state = state
        self.update_stable_state(state)
        self.prev_state_prob = probability
        self.prev_valid_weight = float(1.0 - probability[STATE_INVALID])
        return state

    def update_stable_state(self, state_pred):
        required = max(1, int(getattr(self, "template_pool_state_stable_frames", 1)))
        raw_state = int(state_pred)
        last_raw_state = getattr(self, "last_raw_state", None)
        if last_raw_state is None or raw_state != int(last_raw_state):
            self.last_raw_state = state_pred
            self.state_stable_count = 1
        else:
            self.state_stable_count = int(getattr(self, "state_stable_count", 0)) + 1

        if int(self.state_stable_count) >= required:
            prev_state = getattr(self, "prev_state", None)
            if prev_state is None or int(prev_state) != int(state_pred):
                self.prev_state = state_pred
                self.state_switch_stable_count = None if prev_state is None else 0
            elif self.state_switch_stable_count is not None:
                self.state_switch_stable_count += 1

    def should_update(self, score, frame_id):
        raw_state = getattr(self, "raw_state", self.prev_state)
        if raw_state == STATE_INVALID or self.prev_state == STATE_INVALID:
            return False
        if (
            getattr(self, "use_tri_state", False)
            and int(getattr(self, "state_stable_count", 0)) < int(getattr(self, "template_pool_state_stable_frames", 1))
        ):
            return False
        cooldown = int(getattr(self, "template_pool_state_switch_cooldown", 0))
        switch_count = getattr(self, "state_switch_stable_count", None)
        if cooldown > 0 and switch_count is not None and int(switch_count) < cooldown:
            return False

        update_score = _score_to_float(score)
        if bool(getattr(self, "template_pool_use_valid_weight_for_update", False)):
            valid_weight = float(getattr(self, "prev_valid_weight", 1.0))
            valid_weight = min(max(valid_weight, 0.0), 1.0)
            update_score *= valid_weight
        if bool(getattr(self, "template_pool_use_state_confidence_for_update", False)):
            state_confidence, invalid_prob = self.state_probability_stats()
            state_confidence = min(max(float(state_confidence), 0.0), 1.0)
            invalid_prob = min(max(float(invalid_prob), 0.0), 1.0)
            invalid_threshold = float(getattr(self, "template_pool_invalid_prob_threshold", 1.0))
            if invalid_prob >= invalid_threshold:
                return False
            confidence_threshold = float(getattr(self, "template_pool_state_confidence_threshold", 0.0))
            if state_confidence < confidence_threshold:
                return False
            update_score *= state_confidence * (1.0 - invalid_prob)
        if update_score <= float(self.update_threshold):
            return False

        interval_due = int(frame_id) % max(1, int(self.update_intervals)) == 0
        state_changed = (
            self.last_template_update_state is None
            or int(self.prev_state) != int(self.last_template_update_state)
        )
        return (
            (self.template_pool_update_on_interval and interval_due)
            or (self.template_pool_update_on_state_change and state_changed)
        )

    def add_template(self, template, template_anno, frame_id, score):
        pool = self.active_pool()
        added = pool.add(
            template,
            template_anno,
            frame_id,
            _score_to_float(score),
            reliability_score=_score_to_float(score),
            state_prob=getattr(self, "prev_state_prob", None),
            source_state=getattr(self, "prev_state", None),
        )
        if added:
            self.last_template_update_state = self.prev_state
        return added

    def refresh_templates(self, frame_id):
        pool = self.active_pool()
        if self.use_dual_pool and self.pool_rgb.config.aggregation.enabled:
            best_entry, _ = self.select_dual_pool_entry(frame_id)
            if best_entry is None:
                return [self.pool_rgb.fixed_template], [self.pool_rgb.fixed_template_anno]
            return (
                [self.pool_rgb.fixed_template, best_entry.template],
                [self.pool_rgb.fixed_template_anno, best_entry.template_anno],
            )

        best_entry, _ = pool.select_visual_dynamic_entry(frame_id)
        if best_entry is None:
            return [pool.fixed_template], [pool.fixed_template_anno]
        return [pool.fixed_template, best_entry.template], [pool.fixed_template_anno, best_entry.template_anno]

    def select_dual_pool_entry(self, frame_id):
        aggregation = self.pool_rgb.config.aggregation
        dynamic_count = sum(1 for e in self.pool_rgb.pool if e.source != "init")
        dynamic_count += sum(1 for e in self.pool_nir.pool if e.source != "init")
        if dynamic_count < max(0, int(aggregation.min_dynamic)):
            pool = self.active_pool()
            return pool.select_visual_dynamic_entry(frame_id)

        rgb_entry, rgb_score = self.pool_rgb.select_visual_dynamic_entry(frame_id)
        nir_entry, nir_score = self.pool_nir.select_visual_dynamic_entry(frame_id)
        if rgb_entry is None and nir_entry is None:
            return None, None
        if rgb_entry is None:
            return nir_entry, nir_score
        if nir_entry is None:
            return rgb_entry, rgb_score

        if bool(getattr(aggregation, "use_state_prob_bias", False)):
            state_prob = np.asarray(
                getattr(self, "prev_state_prob", np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                dtype=np.float32,
            ).reshape(-1)
            rgb_prob = float(state_prob[STATE_RGB]) if state_prob.size > STATE_RGB else 0.0
            nir_prob = float(state_prob[STATE_NIR]) if state_prob.size > STATE_NIR else 0.0
            rgb_score += float(aggregation.state_bias) * rgb_prob
            nir_score += float(aggregation.state_bias) * nir_prob
        elif self.prev_state == STATE_RGB:
            rgb_score += float(aggregation.state_bias)
        elif self.prev_state == STATE_NIR:
            nir_score += float(aggregation.state_bias)

        best_entry = rgb_entry if float(rgb_score) >= float(nir_score) else nir_entry
        best_score = rgb_score if best_entry is rgb_entry else nir_score
        return best_entry, best_score

    def aggregate_dual_pool_template(self, frame_id):
        best_entry, _ = self.select_dual_pool_entry(frame_id)
        if best_entry is not None and best_entry.template is not None and best_entry.template_anno is not None:
            return best_entry.template, best_entry.template_anno

        pool = self.active_pool()
        return pool.fixed_template, pool.fixed_template_anno
