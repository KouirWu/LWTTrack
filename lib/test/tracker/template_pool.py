from dataclasses import dataclass, field

import torch


@dataclass
class TemplatePoolEntry:
    template: object = None
    template_anno: object = None
    frame_id: int = 0
    tracking_score: float = 0.0
    source: str = "init"
    update_index: int = 0
    reliability_score: float = None
    target_summary: object = None
    state_prob: object = None
    response_quality: object = None
    predicted_box: object = None
    source_state: object = None


@dataclass
class TemplateAggregationConfig:
    enabled: bool = False
    state_bias: float = 0.3
    use_state_prob_bias: bool = False
    min_dynamic: int = 1


@dataclass
class TemplatePoolConfig:
    enabled: bool = False
    size: int = 8
    max_age_hard: int = 0
    max_age: int = 300
    w_score: float = 1.0
    w_age: float = 0.30
    use_valid_weight_for_update: bool = False
    visual_template_threshold: float = 0.0
    diversity_similarity_threshold: float = 1.01
    aggregation: TemplateAggregationConfig = field(default_factory=TemplateAggregationConfig)


class TemplatePool:
    def __init__(self, config=None):
        self.config = config if config is not None else TemplatePoolConfig()
        self.pool = []
        self.fixed_template = None
        self.fixed_template_anno = None
        self.update_count = 0

    def initialize(self, template, template_anno):
        self.fixed_template = template
        self.fixed_template_anno = template_anno
        self.pool = [
            TemplatePoolEntry(
                template=template,
                template_anno=template_anno,
                frame_id=0,
                tracking_score=1.0,
                source="init",
                update_index=0,
            )
        ]
        self.update_count = 0

    def add(
        self,
        template,
        template_anno,
        frame_id,
        tracking_score,
        reliability_score=None,
        target_summary=None,
        state_prob=None,
        response_quality=None,
        predicted_box=None,
        source_state=None,
    ):
        if not self.config.enabled:
            return False
        if self._is_redundant_dynamic_template(template):
            return False
        self.update_count += 1
        entry = TemplatePoolEntry(
            template=template,
            template_anno=template_anno,
            frame_id=int(frame_id),
            tracking_score=float(tracking_score),
            source="update",
            update_index=self.update_count,
            reliability_score=(
                float(reliability_score)
                if reliability_score is not None
                else float(tracking_score)
            ),
            target_summary=target_summary,
            state_prob=state_prob,
            response_quality=response_quality,
            predicted_box=predicted_box,
            source_state=source_state,
        )
        self.pool.append(entry)
        self._evict_excess(frame_id)
        return True

    def select_visual_dynamic_entry(self, frame_id):
        selectable = [
            entry for entry in self._selectable_entries(frame_id)
            if entry.source != "init"
        ]
        if not selectable:
            return None, None

        best = max(selectable, key=lambda entry: self._entry_score(entry, frame_id))

        score = self._entry_score(best, frame_id)
        threshold = float(self.config.visual_template_threshold)
        if score < threshold:
            return None, score
        return best, score

    def _selectable_entries(self, frame_id):
        dynamic_entries = [e for e in self.pool if e.source != "init"]
        selectable = dynamic_entries if dynamic_entries else self.pool

        hard = int(self.config.max_age_hard)
        if hard > 0 and dynamic_entries:
            fresh_dynamic = [
                e for e in dynamic_entries
                if max(0, int(frame_id) - int(e.frame_id)) <= hard
            ]
            if fresh_dynamic:
                selectable = fresh_dynamic
        return selectable

    def _entry_score(self, entry, frame_id):
        age = max(0, int(frame_id) - int(entry.frame_id))
        age_norm = min(float(age) / max(1, int(self.config.max_age)), 1.0)
        base_score = (
            float(entry.reliability_score)
            if entry.reliability_score is not None
            else float(entry.tracking_score)
        )
        return (
            self.config.w_score * base_score
            - self.config.w_age * age_norm
        )

    def _is_redundant_dynamic_template(self, template):
        threshold = float(getattr(self.config, "diversity_similarity_threshold", 1.01))
        if threshold > 1.0:
            return False

        dynamic_entries = [entry for entry in self.pool if entry.source != "init"]
        if not dynamic_entries:
            return False

        for entry in dynamic_entries:
            similarity = self._template_cosine_similarity(template, entry.template)
            if similarity is not None and similarity > threshold:
                return True
        return False

    @staticmethod
    def _template_tensor(template):
        return template.tensors if hasattr(template, "tensors") else template

    @classmethod
    def _template_cosine_similarity(cls, left, right):
        left_tensor = cls._template_tensor(left)
        right_tensor = cls._template_tensor(right)
        if left_tensor is None or right_tensor is None:
            return None
        if not torch.is_tensor(left_tensor) or not torch.is_tensor(right_tensor):
            return None
        left_flat = left_tensor.detach().float().reshape(-1)
        right_flat = right_tensor.detach().float().reshape(-1)
        if left_flat.numel() != right_flat.numel():
            return None
        left_norm = left_flat.norm()
        right_norm = right_flat.norm()
        if float(left_norm.item()) == 0.0 or float(right_norm.item()) == 0.0:
            return 0.0
        return float(torch.dot(left_flat, right_flat).div(left_norm * right_norm).item())

    def _evict_excess(self, frame_id):
        max_size = max(1, int(self.config.size))
        while len(self.pool) > max_size:
            init_entries = [(i, e) for i, e in enumerate(self.pool) if e.source == "init"]
            non_init = [(i, e) for i, e in enumerate(self.pool) if e.source != "init"]
            if non_init:
                candidates = non_init
            else:
                candidates = init_entries
            worst_idx = min(candidates, key=lambda item: self._entry_score(item[1], frame_id))[0]
            del self.pool[worst_idx]
