import torch
import torch.nn.functional as F


def _flatten_response(response):
    if response is None:
        return None
    if response.dim() in (2, 3, 4):
        return response.flatten(1)
    raise ValueError("Unsupported response shape: {}".format(tuple(response.shape)))


def response_kl_kd_loss_per_sample(student_map, teacher_map, temperature=2.0, align_size=True):
    """Response KD loss per sample. Returns [B] tensor."""
    if student_map is None or teacher_map is None:
        raise ValueError("student_map or teacher_map is None in response KD")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    if align_size and student_map.dim() == 4 and teacher_map.dim() == 4:
        if student_map.shape[-2:] != teacher_map.shape[-2:]:
            teacher_map = F.interpolate(
                teacher_map,
                size=student_map.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

    student = _flatten_response(student_map)
    teacher = _flatten_response(teacher_map)
    if student.shape != teacher.shape:
        raise ValueError(
            "Response KD shape mismatch: student {}, teacher {}".format(
                tuple(student.shape), tuple(teacher.shape)
            )
        )

    log_student = F.log_softmax(student / temperature, dim=-1)
    teacher_prob = F.softmax(teacher / temperature, dim=-1)
    # Per-sample KL: [B]
    kl_per_sample = F.kl_div(log_student, teacher_prob, reduction="none").sum(dim=-1)
    return kl_per_sample * (temperature ** 2)


def attention_map(feature, eps=1e-6):
    """Convert tokens or feature maps to an L2-normalized spatial attention map."""
    if feature.dim() == 3:
        attention = torch.sum(torch.abs(feature), dim=-1)
    elif feature.dim() == 4:
        attention = torch.sum(torch.abs(feature), dim=1).flatten(1)
    else:
        raise ValueError(
            "Unsupported feature shape: {}".format(tuple(feature.shape))
        )
    return attention / (
        torch.linalg.vector_norm(attention, ord=2, dim=-1, keepdim=True) + eps
    )


def _align_attention_map(teacher_attention, student_token_count):
    if teacher_attention.shape[-1] == student_token_count:
        return teacher_attention
    return F.interpolate(
        teacher_attention.unsqueeze(1),
        size=student_token_count,
        mode="linear",
        align_corners=False,
    ).squeeze(1)


def attention_kd_loss_per_sample(
    student_features,
    teacher_features,
    student_layers=None,
    teacher_layers=None,
):
    """Average normalized attention-map MSE per sample. Returns [B] tensor.

    This computes per-sample attention KD loss to enable reliability-weighted KD.
    """
    if student_layers is None:
        student_layers = list(student_features.keys())
    if teacher_layers is None:
        teacher_layers = list(teacher_features.keys())
    if len(student_layers) != len(teacher_layers):
        raise ValueError(
            "Student/teacher attention layer counts differ: {} vs {}".format(
                len(student_layers), len(teacher_layers)
            )
        )
    if not student_layers:
        raise ValueError("Attention KD requires at least one feature layer")

    per_sample_losses = None
    num_layers = 0
    for student_layer, teacher_layer in zip(student_layers, teacher_layers):
        if student_layer not in student_features:
            raise KeyError("Missing student KD layer {}".format(student_layer))
        if teacher_layer not in teacher_features:
            raise KeyError("Missing teacher KD layer {}".format(teacher_layer))
        student_attention = attention_map(student_features[student_layer])
        teacher_attention = attention_map(
            teacher_features[teacher_layer].detach()
        )
        teacher_attention = _align_attention_map(
            teacher_attention,
            student_attention.shape[-1],
        )
        # Per-sample MSE: [B]
        mse_per_sample = F.mse_loss(
            student_attention, teacher_attention, reduction="none"
        ).mean(dim=-1)
        if per_sample_losses is None:
            per_sample_losses = mse_per_sample
        else:
            per_sample_losses = per_sample_losses + mse_per_sample
        num_layers += 1
    return per_sample_losses / num_layers


def get_kd_scale(epoch, warmup_epoch):
    """Return the requested 1-based linear KD warmup for a zero-based epoch."""
    if warmup_epoch <= 0:
        return 1.0
    return min(1.0, float(epoch + 1) / float(warmup_epoch))


def compute_reliable_kd_weights(reliability, exclude_first=True, clamp_range=(0.75, 1.25)):
    """Compute normalized KD weights from TriRTP reliability scores.

    Args:
        reliability: [B, T] tensor of template reliability scores from TriRTP.
            The first template (index 0) is always fixed at 1.0.
        exclude_first: If True, exclude the first template (fixed at 1.0) from
            the mean calculation. Default: True.
        clamp_range: Tuple of (min, max) to clamp the normalized weights.
            Default: (0.75, 1.25).

    Returns:
        weight: [B] tensor of normalized weights with mean ~1.0.
        raw_q: [B] tensor of raw mean reliability for logging.
    """
    if reliability is None or reliability.numel() == 0:
        raise ValueError("reliability is None or empty")

    if reliability.dim() != 2:
        raise ValueError(
            "reliability must be [B, T], got {}".format(tuple(reliability.shape))
        )

    # Exclude first template (fixed reliability=1.0) if requested
    if exclude_first and reliability.shape[1] > 1:
        q = reliability[:, 1:].mean(dim=1)  # [B]
    else:
        q = reliability.mean(dim=1)  # [B]

    # Normalize to keep average KD strength stable
    # weight_i = q_i / mean(q), so mean(weight) = 1.0
    mean_q = q.mean().detach().clamp_min(1e-6)
    weight = q / mean_q

    # Clamp to avoid extreme values
    weight = weight.clamp(min=clamp_range[0], max=clamp_range[1])

    return weight, q


