"""PyTorch reference implementation of the joint ordinal Transformer.

The frozen source is replaceable. It accepts the same ordered clinical inputs
as the refinement branch and returns normalized grade log-probabilities with
shape [batch, outcome, grade], in steatosis then fibrosis order. The source
class below is a trainable reference implementation of that interface.

All architecture settings are supplied by the caller. This module contains
no fitted tensors, model checkpoint, or study-specific settings.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


FEATURES = ("BMI", "age", "ALT", "GGT", "PLT", "triglycerides")
GRADES = ("F0", "F1", "F2", "F3/F4")
N_GRADES = len(GRADES)
N_CUTOFFS = N_GRADES - 1


@dataclass(frozen=True)
class EncoderSettings:
    width: int
    depth: int
    attention_heads: int
    feedforward_width: int
    dropout: float


def check_inputs(inputs: Tensor) -> None:
    if inputs.ndim != 2 or inputs.shape[-1] != len(FEATURES):
        raise ValueError(f"Expected columns in this order: {FEATURES}")


class NumericalTokenizer(nn.Module):
    """Learn one affine embedding for each numerical feature."""

    def __init__(self, width: int):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(len(FEATURES), width))
        self.offset = nn.Parameter(torch.empty_like(self.scale))
        nn.init.xavier_uniform_(self.scale)
        nn.init.zeros_(self.offset)

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs.unsqueeze(-1) * self.scale + self.offset


class AttentionUpdate(nn.Module):
    def __init__(self, settings: EncoderSettings):
        super().__init__()
        width = settings.width
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(
            width, settings.attention_heads, dropout=settings.dropout, batch_first=True
        )
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, settings.feedforward_width),
            nn.GELU(),
            nn.Dropout(settings.dropout),
            nn.Linear(settings.feedforward_width, width),
        )

    def forward(self, query: Tensor, memory: Tensor) -> Tensor:
        keys = self.memory_norm(memory)
        update, _ = self.attention(self.query_norm(query), keys, keys, need_weights=False)
        hidden = query + update
        return hidden + self.feedforward(hidden)


def encoder_layer(settings: EncoderSettings) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        d_model=settings.width,
        nhead=settings.attention_heads,
        dim_feedforward=settings.feedforward_width,
        dropout=settings.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class ReferenceOrdinalSource(nn.Module):
    """Example source with one four-grade ordinal tree for each liver outcome."""

    def __init__(self, settings: EncoderSettings):
        super().__init__()
        if settings.depth < 1:
            raise ValueError("The source encoder requires at least one layer")
        self.tokenizer = NumericalTokenizer(settings.width)
        self.layers = nn.ModuleList(encoder_layer(settings) for _ in range(settings.depth))
        self.queries = nn.Parameter(torch.empty(2 * N_CUTOFFS, settings.width))
        nn.init.xavier_uniform_(self.queries)
        self.readout = AttentionUpdate(settings)
        self.head = nn.Linear(settings.width, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        check_inputs(inputs)
        fields = self.tokenizer(inputs)
        for layer in self.layers:
            fields = layer(fields)
        query = self.queries.expand(inputs.size(0), -1, -1)
        nodes = self.head(self.readout(query, fields)).reshape(-1, 2, N_CUTOFFS)
        root, lower, upper = nodes.unbind(-1)
        return torch.stack(
            (
                F.logsigmoid(-root) + F.logsigmoid(-lower),
                F.logsigmoid(-root) + F.logsigmoid(lower),
                F.logsigmoid(root) + F.logsigmoid(-upper),
                F.logsigmoid(root) + F.logsigmoid(upper),
            ),
            dim=-1,
        )


class CutoffLayer(nn.Module):
    def __init__(self, settings: EncoderSettings):
        super().__init__()
        self.field_encoder = encoder_layer(settings)
        self.pairs_read_fields = AttentionUpdate(settings)
        self.fields_read_pairs = AttentionUpdate(settings)
        self.grades_read_tokens = AttentionUpdate(settings)
        self.cutoffs_read_tokens = AttentionUpdate(settings)
        self.contrast = nn.Linear(settings.width, settings.width, bias=False)

    def forward(self, fields, pairs, grades, queries, grade_contrast):
        fields = self.field_encoder(fields)
        pairs = self.pairs_read_fields(pairs, fields)
        fields = self.fields_read_pairs(fields, pairs)
        memory = torch.cat((fields, pairs), dim=1)
        grades = self.grades_read_tokens(grades, memory)
        grade_means = grades.unflatten(1, (N_GRADES, -1)).mean(dim=2)
        contrast = grade_contrast @ grade_means
        queries = self.cutoffs_read_tokens(queries + self.contrast(contrast), memory)
        return fields, pairs, grades, queries


class FibrosisCutoffEncoder(nn.Module):
    """Field and pair tokens, four grade states, and cutoff-to-field feedback."""

    def __init__(self, settings: EncoderSettings, *, metric_width: int, tokens_per_grade: int):
        super().__init__()
        if settings.depth < 2 or metric_width < 1 or tokens_per_grade < 1:
            raise ValueError("The feedback branch needs two or more layers and nonempty states")
        width = settings.width
        self.tokenizer = NumericalTokenizer(width)
        pairs = torch.triu_indices(len(FEATURES), len(FEATURES), offset=1)
        self.register_buffer("pairs", pairs, persistent=False)
        self.pair_ids = nn.Parameter(torch.empty(pairs.size(1), width))
        self.grade_tokens = nn.Parameter(torch.empty(N_GRADES * tokens_per_grade, width))
        self.cutoff_queries = nn.Parameter(torch.empty(N_CUTOFFS, width))
        for table in (self.pair_ids, self.grade_tokens, self.cutoff_queries):
            nn.init.xavier_uniform_(table)
        self.pair_projection = nn.Linear(3 * width, width)
        self.patient_context = nn.Linear(width, width, bias=False)
        self.layers = nn.ModuleList(CutoffLayer(settings) for _ in range(settings.depth))
        self.feedback_attention = nn.ModuleList(
            AttentionUpdate(settings) for _ in range(settings.depth - 1)
        )
        self.feedback_projection = nn.ModuleList(
            nn.Linear(width, width, bias=False) for _ in self.feedback_attention
        )
        for projection in self.feedback_projection:
            nn.init.zeros_(projection.weight)

        above = torch.arange(N_GRADES) >= torch.arange(1, N_GRADES)[:, None]
        below = ~above
        upper = above / above.sum(dim=-1, keepdim=True)
        lower = below / below.sum(dim=-1, keepdim=True)
        self.register_buffer("grade_contrast", upper - lower, persistent=False)
        self.metric = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, metric_width, bias=False))

    def forward(self, inputs: Tensor) -> Tensor:
        fields = self.tokenizer(inputs)
        left, right = (fields[:, index] for index in self.pairs)
        pair_features = torch.cat((left + right, (left - right).abs(), left * right), dim=-1)
        pairs = self.pair_ids + self.pair_projection(pair_features)
        grades = self.grade_tokens + self.patient_context(fields.mean(dim=1)).unsqueeze(1)
        queries = self.cutoff_queries.expand(inputs.size(0), -1, -1)
        for i, layer in enumerate(self.layers):
            fields, pairs, grades, queries = layer(
                fields, pairs, grades, queries, self.grade_contrast.to(fields)
            )
            if i < len(self.feedback_projection):
                update = self.feedback_attention[i](fields, queries) - fields
                fields = fields + self.feedback_projection[i](update)
        return F.normalize(self.metric(queries), dim=-1)


def cutoff_logits(log_probabilities: Tensor) -> Tensor:
    """Log odds of reaching each cutoff, in ascending cutoff order."""
    return torch.stack(
        [
            log_probabilities[..., k:].logsumexp(-1) - log_probabilities[..., :k].logsumexp(-1)
            for k in range(1, N_GRADES)
        ],
        dim=-1,
    )


def order_preserving_update(base: Tensor, shift: Tensor, gap_fraction: float) -> Tensor:
    """Limit all proposed corrections by the same scale for each record."""
    base, shift = base.double(), shift.double()
    budget = -base.diff(dim=-1) * gap_fraction
    closing = shift.diff(dim=-1)
    constrained = closing > budget
    denominator = torch.where(constrained, closing, torch.ones_like(closing))
    bounds = torch.where(constrained, budget / denominator, torch.ones_like(closing))
    corrected = base + bounds.amin(dim=-1, keepdim=True) * shift
    return corrected.cummin(dim=-1).values  # Guard against floating-point ties.


def grade_probabilities(logits: Tensor) -> Tensor:
    cumulative = logits.sigmoid()
    return torch.cat(
        (torch.sigmoid(-logits[..., :1]), -cumulative.diff(dim=-1), cumulative[..., -1:]),
        dim=-1,
    )


class JointPrediction(NamedTuple):
    steatosis: Tensor
    fibrosis: Tensor


class RefinementStates(NamedTuple):
    source_fibrosis_log_prob: Tensor
    source_cutoff_logits: Tensor
    corrected_cutoff_logits: Tensor
    cutoff_embeddings: Tensor


class JointOrdinalTransformer(nn.Module):
    """Return both disease-grade distributions in one forward call."""

    def __init__(
        self,
        source: nn.Module,
        settings: EncoderSettings,
        *,
        metric_width: int,
        tokens_per_grade: int,
        gap_fraction: float,
    ):
        super().__init__()
        if not 0 < gap_fraction < 1:
            raise ValueError("gap_fraction must lie strictly between zero and one")
        self.source = source.requires_grad_(False).eval()
        self.source.zero_grad(set_to_none=True)
        self.encoder = FibrosisCutoffEncoder(
            settings, metric_width=metric_width, tokens_per_grade=tokens_per_grade
        )
        self.gap_fraction = gap_fraction
        # Identical initial directions make the initial residual zero.
        direction = torch.empty(N_CUTOFFS, metric_width)
        nn.init.xavier_uniform_(direction)
        self.directions = nn.Parameter(torch.stack((direction, direction), dim=1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.source.eval()
        return self

    @torch.no_grad()
    def source_predictions(self, inputs: Tensor) -> Tensor:
        check_inputs(inputs)
        result = self.source(inputs)
        if result.shape != (inputs.size(0), 2, N_GRADES):
            raise ValueError("The source must return grade log-probabilities [batch, 2, 4]")
        return result

    def refinement_states(self, inputs: Tensor, source_fibrosis: Tensor) -> RefinementStates:
        features = self.encoder(inputs)
        directions = F.normalize(self.directions, dim=-1)
        negative, positive = directions.unbind(dim=1)
        shift = (features * (positive - negative)).sum(dim=-1)
        base = cutoff_logits(source_fibrosis.double()).cummin(dim=-1).values
        logits = order_preserving_update(base, shift, self.gap_fraction)
        return RefinementStates(source_fibrosis, base, logits, features)

    def forward(self, inputs: Tensor) -> JointPrediction:
        steatosis, fibrosis = self.source_predictions(inputs).unbind(dim=1)
        state = self.refinement_states(inputs, fibrosis)
        return JointPrediction(steatosis.exp(), grade_probabilities(state.corrected_cutoff_logits))
