import torch
import torch.nn as nn
import torch.nn.functional as F

def build_search_state_head(embed_dim, hidden_dim, num_states):
    """Shared classifier for search and template states."""
    return nn.Sequential(
        nn.LayerNorm(embed_dim),
        nn.Linear(embed_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, num_states),
    )


def search_state_summary(tokens):
    return tokens.mean(dim=tuple(range(1, tokens.ndim - 1)))


class TargetSummaryExtractor(nn.Module):
    """Masked average pooling over target template tokens."""

    def forward(self, template_tokens, target_mask=None):
        if template_tokens.dim() != 4:
            raise ValueError(
                "template_tokens must have shape [B, T, L, C], got {}".format(
                    tuple(template_tokens.shape)
                )
            )

        if target_mask is None:
            return template_tokens.mean(dim=2)

        if target_mask.shape != template_tokens.shape[:3]:
            raise ValueError(
                "target_mask shape {} is incompatible with template_tokens {}".format(
                    tuple(target_mask.shape),
                    tuple(template_tokens.shape),
                )
            )

        mask = target_mask.to(device=template_tokens.device, dtype=template_tokens.dtype)
        denom = mask.sum(dim=2, keepdim=True).clamp_min(1e-6)
        return (template_tokens * mask.unsqueeze(-1)).sum(dim=2) / denom


class TemporalReliabilityCalibrator(nn.Module):
    """Predicts reliability for historical summaries while pinning the first frame."""

    def __init__(self, embed_dim, metadata_dim=3, hidden_ratio=2.0, dropout=0.0):
        super().__init__()
        hidden_dim = max(1, int(embed_dim * float(hidden_ratio)))
        self.embed_dim = int(embed_dim)
        self.metadata_dim = int(metadata_dim)
        input_dim = self.embed_dim + 1 + self.metadata_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, summaries, state_prob=None, metadata=None):
        if summaries.dim() != 3:
            raise ValueError(
                "summaries must have shape [B, T, C], got {}".format(tuple(summaries.shape))
            )

        initial_summary = summaries[:, :1, :]
        sim_init = F.cosine_similarity(summaries, initial_summary.expand_as(summaries), dim=-1)
        features = [summaries, sim_init.unsqueeze(-1)]

        if metadata is not None:
            if metadata.shape[:2] != summaries.shape[:2]:
                raise ValueError(
                    "metadata shape {} is incompatible with summaries {}".format(
                        tuple(metadata.shape),
                        tuple(summaries.shape),
                    )
                )
            meta = metadata.to(device=summaries.device, dtype=summaries.dtype)
            if meta.size(-1) < self.metadata_dim:
                pad = meta.new_zeros(*meta.shape[:-1], self.metadata_dim - meta.size(-1))
                meta = torch.cat([meta, pad], dim=-1)
            features.append(meta[..., :self.metadata_dim])
        elif state_prob is not None:
            if state_prob.shape[:2] != summaries.shape[:2]:
                raise ValueError(
                    "state_prob shape {} is incompatible with summaries {}".format(
                        tuple(state_prob.shape),
                        tuple(summaries.shape),
                    )
                )
            prob = state_prob.to(device=summaries.device, dtype=summaries.dtype)
            if prob.size(-1) < self.metadata_dim:
                pad = prob.new_zeros(*prob.shape[:-1], self.metadata_dim - prob.size(-1))
                prob = torch.cat([prob, pad], dim=-1)
            features.append(prob[..., :self.metadata_dim])
        else:
            features.append(summaries.new_zeros(*summaries.shape[:2], self.metadata_dim))

        reliability = torch.sigmoid(self.net(torch.cat(features, dim=-1))).squeeze(-1)
        if reliability.size(1) > 0:
            initial_reliability = reliability.new_ones(reliability.size(0), 1)
            reliability = torch.cat([initial_reliability, reliability[:, 1:]], dim=1)
        return reliability


class TemporalGuidanceSynthesizer(nn.Module):
    """Turns reliable history summaries into learnable temporal prior tokens."""

    def __init__(self, embed_dim, num_prior_tokens=4, hidden_ratio=2.0, dropout=0.0):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_prior_tokens = int(num_prior_tokens)
        hidden_dim = max(1, int(embed_dim * float(hidden_ratio)))
        self.base_prior = nn.Parameter(torch.zeros(1, self.num_prior_tokens, self.embed_dim))
        self.modulator = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_prior_tokens * self.embed_dim),
        )

    def forward(self, summaries, reliability):
        if summaries.shape[:2] != reliability.shape:
            raise ValueError(
                "reliability shape {} is incompatible with summaries {}".format(
                    tuple(reliability.shape),
                    tuple(summaries.shape),
                )
            )

        weights = reliability.to(device=summaries.device, dtype=summaries.dtype).clamp_min(0.0)
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        context = (summaries * weights.unsqueeze(-1)).sum(dim=1) / denom
        delta = self.modulator(context).view(-1, self.num_prior_tokens, self.embed_dim)
        return self.base_prior.to(dtype=summaries.dtype) + delta


class TriRTP(nn.Module):
    """TriRTP block for LWTTrack token streams."""

    def __init__(
        self,
        embed_dim,
        num_prior_tokens=4,
        hidden_ratio=2.0,
        dropout=0.0,
        joint_state=False,
        num_states=3,
        state_gate_mode="dot_product",
        state_gate_min=0.0,
        detach_state_prob=False,
    ):
        super().__init__()
        hidden_dim = max(1, int(embed_dim * float(hidden_ratio)))
        self.joint_state = bool(joint_state)
        self.num_states = int(num_states)
        self.state_gate_mode = str(state_gate_mode).lower()
        if self.state_gate_mode not in ("dot_product", "template_validity"):
            raise ValueError("Unsupported state gate mode: {}".format(state_gate_mode))
        self.state_gate_min = float(state_gate_min)
        if not 0.0 <= self.state_gate_min <= 1.0:
            raise ValueError("state_gate_min must be in [0, 1]")
        self.detach_state_prob = bool(detach_state_prob)
        self.extractor = TargetSummaryExtractor()
        self.calibrator = TemporalReliabilityCalibrator(
            embed_dim=embed_dim,
            metadata_dim=3,
            hidden_ratio=hidden_ratio,
            dropout=dropout,
        )
        self.synthesizer = TemporalGuidanceSynthesizer(
            embed_dim=embed_dim,
            num_prior_tokens=num_prior_tokens,
            hidden_ratio=hidden_ratio,
            dropout=dropout,
        )
        self.state_head = (
            build_search_state_head(embed_dim, hidden_dim, self.num_states)
            if self.joint_state
            else None
        )
        self.last_template_state_logits = None
        self.last_search_state_logits = None
        self.last_base_reliability = None
        self.last_state_gate = None

    def forward(
        self,
        template_tokens,
        target_mask=None,
        state_prob=None,
        metadata=None,
        search_tokens=None,
    ):
        summaries = self.extractor(template_tokens, target_mask=target_mask)
        if self.joint_state:
            if search_tokens is None or search_tokens.dim() != 4:
                raise ValueError("joint-state TriRTP requires search_tokens shaped [B, S, L, C]")
            self.last_template_state_logits = self.state_head(summaries)
            search_summary = search_state_summary(search_tokens)
            self.last_search_state_logits = self.state_head(search_summary)
            template_prob = F.softmax(self.last_template_state_logits, dim=-1)
            search_prob = F.softmax(self.last_search_state_logits, dim=-1)
            gate_template_prob = template_prob.detach() if self.detach_state_prob else template_prob
            gate_search_prob = search_prob.detach() if self.detach_state_prob else search_prob
            if self.state_gate_mode == "template_validity":
                state_gate = 1.0 - gate_template_prob[..., 2]
            else:
                state_gate = (
                    gate_template_prob * gate_search_prob.unsqueeze(1)
                ).sum(dim=-1)
                if self.num_states >= 3:
                    state_gate = state_gate * (1.0 - gate_template_prob[..., 2])
            state_gate = self.state_gate_min + (1.0 - self.state_gate_min) * state_gate
            base_reliability = self.calibrator(
                summaries,
                state_prob=gate_template_prob,
            )
            reliability = base_reliability * state_gate
            if reliability.size(1) > 0:
                reliability = torch.cat(
                    [reliability.new_ones(reliability.size(0), 1), reliability[:, 1:]],
                    dim=1,
                )
            self.last_base_reliability = base_reliability.detach()
            self.last_state_gate = state_gate.detach()
        else:
            self.last_template_state_logits = None
            self.last_search_state_logits = None
            self.last_state_gate = None
            reliability = self.calibrator(summaries, state_prob=state_prob, metadata=metadata)
            self.last_base_reliability = reliability.detach()
        prior_tokens = self.synthesizer(summaries, reliability)
        return prior_tokens, reliability
