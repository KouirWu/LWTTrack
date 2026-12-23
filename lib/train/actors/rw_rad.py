import torch

from lib.models.lwttrack.kd_forward_utils import capture_encoder_features

from .kd_losses import (
    attention_kd_loss_per_sample,
    compute_reliable_kd_weights,
    get_kd_scale,
    response_kl_kd_loss_per_sample,
)
from .lwttrack import LWTTrack_Actor


class RWRADActor(LWTTrack_Actor):
    """Train the B224 student with a frozen L224 teacher and RW-RAD."""

    def __init__(
        self,
        net,
        teacher_net,
        objective,
        loss_weight,
        settings,
        cfg,
        teacher_cfg,
    ):
        super().__init__(
            net=net,
            objective=objective,
            loss_weight=loss_weight,
            settings=settings,
            cfg=cfg,
        )
        self.teacher_net = teacher_net
        self.teacher_cfg = teacher_cfg
        self.kd_cfg = cfg.RW_RAD
        if not bool(self.kd_cfg.ENABLE):
            raise ValueError("RWRADActor requires RW_RAD.ENABLE=true")
        self._freeze_teacher()

    def _freeze_teacher(self):
        self.teacher_net.eval()
        for parameter in self.teacher_net.parameters():
            parameter.requires_grad_(False)

    def _extract_teacher_reliability(self):
        """Extract temporal prior reliability from teacher network.

        Returns:
            reliability: [B, T] tensor or None if not available.
        """
        root = getattr(self.teacher_net, "module", self.teacher_net)
        body = getattr(getattr(root, "encoder", None), "body", None)
        return getattr(body, "last_temporal_prior_reliability", None)

    def to(self, device):
        super().to(device)
        self.teacher_net.to(device)

    def train(self, mode=True):
        super().train(mode)
        self.teacher_net.eval()

    def _forward_with_features(self, data, network, model_cfg, layers):
        with capture_encoder_features(network, layers) as captured:
            outputs = self.forward_pass(
                data,
                network=network,
                model_cfg=model_cfg,
            )
        outputs["score_map_ctr"] = outputs["score_map"]
        outputs["encoder_features"] = dict(captured)
        return outputs

    def __call__(self, data):
        student_layers = list(self.kd_cfg.FEATURE_LAYERS_STUDENT)
        teacher_layers = list(self.kd_cfg.FEATURE_LAYERS_TEACHER)
        student = self._forward_with_features(data, self.net, self.cfg, student_layers)
        tracking_loss, status = self.compute_losses(student, data)

        with torch.no_grad():
            teacher = self._forward_with_features(
                data, self.teacher_net, self.teacher_cfg, teacher_layers
            )
        reliability = self._extract_teacher_reliability()
        if reliability is None:
            raise RuntimeError("RW-RAD requires template reliability scores from the teacher")
        weight, raw_q = compute_reliable_kd_weights(reliability)

        response_per_sample = response_kl_kd_loss_per_sample(
            student["score_map_ctr"], teacher["score_map_ctr"],
            temperature=self.kd_cfg.TEMPERATURE,
        )
        attention_per_sample = attention_kd_loss_per_sample(
            student["encoder_features"], teacher["encoder_features"],
            student_layers=student_layers, teacher_layers=teacher_layers,
        )
        response = (weight * response_per_sample).mean()
        attention = (weight * attention_per_sample).mean()
        epoch_index = max(0, int(data.get("epoch", 1)) - 1)
        scale = get_kd_scale(epoch_index, self.kd_cfg.KD_WARMUP_EPOCH)
        distillation = scale * (
            self.kd_cfg.RESPONSE_KD_WEIGHT * response
            + self.kd_cfg.ATTENTION_KD_WEIGHT * attention
        )
        total = tracking_loss + distillation
        status.update({
            "Loss/track_gt": tracking_loss.detach().item(),
            "Loss/response_kd": response.detach().item(),
            "Loss/attention_kd": attention.detach().item(),
            "Loss/kd_total": distillation.detach().item(),
            "Loss/total": total.detach().item(),
            "RW-RAD/scale": scale,
            "RW-RAD/reliability_q_mean": raw_q.mean().detach().item(),
            "RW-RAD/reliability_q_std": raw_q.std(unbiased=False).detach().item(),
            "RW-RAD/weight_mean": weight.mean().detach().item(),
            "RW-RAD/weight_std": weight.std(unbiased=False).detach().item(),
        })
        return total, status
