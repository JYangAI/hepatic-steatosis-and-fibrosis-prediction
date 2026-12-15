"""Training procedure for the joint ordinal Transformer, using caller-owned data.

Typical order of use:
  1. Fit FittedPreprocessing on a subset of the training partition and use it
     to transform the six features in training, validation and test.
  2. Fit ReferenceOrdinalSource with train_source, or supply a source already
     trained on the development data through the interface in the model file.
  3. Pass that source to JointOrdinalTransformer and run train_refinement
     with training-partition records only. Validation and external assessment
     use model.eval() with the same preprocessing as training.

Both tasks use grades encoded in increasing order as integers from zero to
three. The highest fibrosis category combines F3 and F4. Liver stiffness is
a training target in this file and is never an input to the prediction model.
No data loading from the study or checkpoint persistence is built in.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from joint_ordinal_transformer import (
    N_CUTOFFS,
    N_GRADES,
    JointOrdinalTransformer,
    check_inputs,
    cutoff_logits,
)


OptimizerFactory = Callable[[Iterable[nn.Parameter]], torch.optim.Optimizer]


@dataclass(frozen=True)
class FittedPreprocessing:
    median: Tensor
    lower: Tensor
    upper: Tensor
    mean: Tensor
    scale: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, training_inputs: Tensor, *, lower_quantile: float, upper_quantile: float):
        """Estimate all statistics from the caller's training subset."""
        check_inputs(training_inputs)
        if not 0 <= lower_quantile < upper_quantile <= 1:
            raise ValueError("Clipping quantiles must be increasing and within [0, 1]")
        finite = training_inputs.isfinite()
        if not finite.any(dim=0).all():
            raise ValueError("Each predictor needs a finite training observation")
        observed = torch.where(finite, training_inputs, torch.nan)
        median = torch.nanquantile(observed, 0.5, dim=0)
        filled = torch.where(finite, training_inputs, median)
        bounds = filled.quantile(filled.new_tensor((lower_quantile, upper_quantile)), dim=0)
        lower, upper = bounds.unbind()
        clipped = filled.clamp(min=lower, max=upper)
        scale = clipped.std(dim=0, correction=0)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        return cls(median, lower, upper, clipped.mean(dim=0), scale)

    def transform(self, inputs: Tensor) -> Tensor:
        check_inputs(inputs)
        filled = torch.where(inputs.isfinite(), inputs, self.median.to(inputs))
        clipped = filled.clamp(min=self.lower.to(inputs), max=self.upper.to(inputs))
        return (clipped - self.mean.to(inputs)) / self.scale.to(inputs)


@dataclass(frozen=True)
class LossWeights:
    grade: float
    cumulative: float
    cross_grade: float
    source_logits: float
    source_distribution: float
    triplet: float
    stiffness: float


@dataclass(frozen=True)
class RefinementSchedule:
    triplet_epochs: int
    stiffness_epochs: int
    final_epochs: int
    batch_size: int
    matched_examples_per_batch: int
    triplet_margin: float
    triplet_temperature: float
    weights: LossWeights


class MatchedSets(NamedTuple):
    triplets: Tensor
    stiffness_pairs: Tensor


def cumulative_targets(grades: Tensor) -> Tensor:
    return grades.unsqueeze(-1) >= torch.arange(1, N_GRADES, device=grades.device)


def batches(length: int, batch_size: int, device, generator: torch.Generator):
    return torch.randperm(length, device=device, generator=generator).split(batch_size)


def check_grades(grades: Tensor, shape: tuple) -> None:
    if grades.shape != shape or grades.dtype != torch.long:
        raise ValueError(f"Expected integer grade labels with shape {shape}")
    if not ((grades >= 0) & (grades < N_GRADES)).all():
        raise ValueError("Grade labels are outside the four-grade outcome scale")


def train_source(
    source: nn.Module,
    training_inputs: Tensor,
    joint_grades: Tensor,
    *,
    epochs: int,
    batch_size: int,
    cumulative_weight: float,
    optimizer_factory: OptimizerFactory,
    generator: torch.Generator,
) -> None:
    """Train a compatible source on both outcomes before freezing it.

    The source, inputs, labels and generator must be on the same device.
    """
    check_inputs(training_inputs)
    check_grades(joint_grades, (len(training_inputs), 2))
    if not len(training_inputs) or epochs < 1 or batch_size < 1 or cumulative_weight < 0:
        raise ValueError("Source training requires records and a valid training schedule")
    optimizer = optimizer_factory(source.parameters())
    source.train()
    for _ in range(epochs):
        for idx in batches(len(training_inputs), batch_size, training_inputs.device, generator):
            log_prob = source(training_inputs[idx])
            grade = joint_grades[idx]
            nll = F.nll_loss(log_prob.flatten(0, 1), grade.flatten())
            logits = cutoff_logits(log_prob)
            ordinal = F.binary_cross_entropy_with_logits(logits, cumulative_targets(grade).to(logits))
            optimizer.zero_grad(set_to_none=True)
            (nll + cumulative_weight * ordinal).backward()
            optimizer.step()
    source.eval()


def nearest_records(scores: Tensor, anchors: Tensor, pool: Tensor) -> Tensor:
    """Find a source-score neighbour in a sorted pool, excluding the anchor."""
    order = pool[scores[pool].argsort(stable=True)]
    ordered_scores = scores[order]
    center = torch.searchsorted(ordered_scores, scores[anchors])
    candidate_slots = center[:, None] + torch.arange(-1, 2, device=scores.device)
    candidates = order[candidate_slots.clamp(0, len(pool) - 1)]
    valid = (candidate_slots >= 0) & (candidate_slots < len(pool)) & (candidates != anchors[:, None])
    distance = (scores[candidates] - scores[anchors, None]).abs().masked_fill(~valid, torch.inf)
    return candidates.gather(1, distance.argmin(dim=1, keepdim=True)).squeeze(1)


@torch.no_grad()
def match_training_records(source_logits: Tensor, grades: Tensor, stiffness: Tensor) -> MatchedSets:
    """Build cutoff triplets and same-grade pairs using training scores only.

    Triplet columns are anchor, same-side record, opposite-side record and
    cutoff index. Stiffness pair columns are first record, second record and
    cutoff index. For the latter, both measurements must be finite and positive.
    """
    triplets, within_grade = [], []
    valid_stiffness = stiffness.isfinite() & (stiffness > 0)
    for cutoff in range(N_CUTOFFS):
        scores = source_logits[:, cutoff].contiguous()
        lower = torch.where(grades <= cutoff)[0]
        upper = torch.where(grades > cutoff)[0]
        for anchors, other in ((lower, upper), (upper, lower)):
            if len(anchors) < 2 or not len(other):
                continue
            same = nearest_records(scores, anchors, anchors)
            opposite = nearest_records(scores, anchors, other)
            triplets.append(torch.stack((anchors, same, opposite, torch.full_like(anchors, cutoff)), dim=1))
        for grade in range(N_GRADES):
            group = torch.where((grades == grade) & valid_stiffness)[0]
            if len(group) >= 2:
                near = nearest_records(scores, group, group)
                within_grade.append(torch.stack((group, near, torch.full_like(group, cutoff)), dim=1))
    if not triplets or not within_grade:
        raise ValueError("Training data need crossing triplets and same-grade stiffness pairs")
    return MatchedSets(torch.cat(triplets), torch.cat(within_grade))


def grade_log_probability_from_cutoffs(logits: Tensor) -> Tensor:
    """Stable log form of the differences between cumulative probabilities."""
    upper, lower = logits[:, :-1], logits[:, 1:]
    gap_mass = (-torch.expm1(lower - upper)).clamp_min(torch.finfo(logits.dtype).tiny)
    middle = F.logsigmoid(upper) + F.logsigmoid(-lower) + gap_mass.log()
    return torch.cat((F.logsigmoid(-logits[:, :1]), middle, F.logsigmoid(logits[:, -1:])), dim=1)


def sample_rows(bank: Tensor, size: int, generator: torch.Generator) -> Tensor:
    return bank[torch.randint(len(bank), (size,), device=bank.device, generator=generator)]


def supervised_refinement_loss(
    model, inputs, source_fibrosis, grades, batch, triplet, schedule, *, use_triplets
):
    a, same, other, cutoff = triplet.unbind(dim=1)
    parts = (batch, a, other, same) if use_triplets else (batch, a, other)
    row = torch.cat(parts)
    sizes = tuple(len(part) for part in parts)
    state = model.refinement_states(inputs[row], source_fibrosis[row])
    logits, a_logit, o_logit, *_ = state.corrected_cutoff_logits.split(sizes)
    log_prob = grade_log_probability_from_cutoffs(logits)
    labels = grades[batch]
    idx = torch.arange(len(cutoff), device=cutoff.device)
    score_difference = a_logit[idx, cutoff] - o_logit[idx, cutoff]
    crossing = torch.where(grades[a] > cutoff, score_difference, -score_difference)

    w = schedule.weights
    loss = (
        w.grade * F.nll_loss(log_prob, labels)
        + w.cumulative * F.binary_cross_entropy_with_logits(logits, cumulative_targets(labels).to(logits))
        + w.cross_grade * F.softplus(-crossing).mean()
        + w.source_logits * F.smooth_l1_loss(logits, state.source_cutoff_logits[:len(batch)])
        + w.source_distribution * F.kl_div(
            log_prob, state.source_fibrosis_log_prob[:len(batch)].to(log_prob),
            reduction="batchmean", log_target=True,
        )
    )
    if use_triplets:
        _, a_embed, o_embed, s_embed = state.cutoff_embeddings.split(sizes)
        contrast = (
            a_embed[idx, cutoff] * (s_embed[idx, cutoff] - o_embed[idx, cutoff])
        ).sum(dim=-1)
        loss = loss + w.triplet * F.softplus(
            (schedule.triplet_margin - contrast) / schedule.triplet_temperature
        ).mean()
    return loss


def stiffness_loss(model, head, inputs, grades, log_stiffness, scale, matched_pairs):
    first, second, cutoff = matched_pairs.unbind(dim=1)
    idx = torch.arange(len(first), device=first.device)
    pair_embeddings = model.encoder(inputs[torch.cat((first, second))])
    first_pos, second_pos = head(pair_embeddings).chunk(2)
    grade = grades[first]
    estimate = first_pos[idx, cutoff, grade] - second_pos[idx, cutoff, grade]
    target = (log_stiffness[first] - log_stiffness[second]) / scale[cutoff]
    return F.mse_loss(estimate, target.to(estimate))


def train_refinement(
    model: JointOrdinalTransformer,
    training_inputs: Tensor,
    fibrosis_grades: Tensor,
    stiffness: Tensor,
    *,
    schedule: RefinementSchedule,
    optimizer_factory: OptimizerFactory,
    generator: torch.Generator,
) -> None:
    """Run triplet training, within-grade supervision and final joint objectives.

    The provided tensors must contain training records only. All tensors and
    the generator must be on the model's device. Stiffness must be on its
    original measurement scale. Missing measurements are skipped for pairing.
    """
    check_inputs(training_inputs)
    count = len(training_inputs)
    check_grades(fibrosis_grades, (count,))
    if stiffness.shape != (count,) or not stiffness.is_floating_point():
        raise ValueError("Expected one floating-point stiffness measurement per training record")
    if min(schedule.triplet_epochs, schedule.stiffness_epochs, schedule.final_epochs,
           schedule.batch_size, schedule.matched_examples_per_batch) < 1:
        raise ValueError("All stage lengths and batch sizes must be positive")
    if schedule.triplet_temperature <= 0:
        raise ValueError("Triplet temperature must be positive")
    if not count or not training_inputs.isfinite().all():
        raise ValueError("Training predictors must be nonempty, imputed and finite")
    w = schedule.weights
    with torch.no_grad():
        cached_source = torch.cat(
            [model.source_predictions(chunk)[:, 1] for chunk in training_inputs.split(schedule.batch_size)]
        )
        source_logits = cutoff_logits(cached_source.double())
        if not source_logits.isfinite().all():
            raise ValueError("The frozen source must yield finite logits for all cutoffs")
        matches = match_training_records(source_logits, fibrosis_grades, stiffness)
        early, late, cut = matches.stiffness_pairs.unbind(dim=1)
        log_stiffness = stiffness.double().masked_fill(~(stiffness > 0), torch.nan).log()
        differences = log_stiffness[early] - log_stiffness[late]
        scales = []
        for k in range(N_CUTOFFS):
            selected = differences[(cut == k) & (differences != 0)].abs()
            scales.append(selected.median() if selected.numel() else differences.new_ones(()))
        stiffness_scale = torch.stack(scales)

    # Grade-conditional projections of the cutoff embeddings, used only in training.
    head = nn.Linear(model.directions.size(-1), N_GRADES, bias=False).to(training_inputs)
    main_parameters = tuple(p for p in model.parameters() if p.requires_grad)
    auxiliary_parameters = tuple(head.parameters()) + tuple(model.encoder.feedback_projection.parameters())
    optimizer = optimizer_factory((*main_parameters, *head.parameters()))

    phases = (
        (schedule.triplet_epochs, True, True, False),
        (schedule.stiffness_epochs, False, False, True),
        (schedule.final_epochs, True, False, True),
    )
    for epochs, use_grades, use_triplets, use_stiffness in phases:
        model.train()
        for _ in range(epochs):
            for batch in batches(count, schedule.batch_size, training_inputs.device, generator):
                optimizer.zero_grad(set_to_none=True)
                if use_grades:
                    triplet = sample_rows(matches.triplets, schedule.matched_examples_per_batch, generator)
                    loss = supervised_refinement_loss(
                        model, training_inputs, cached_source, fibrosis_grades, batch, triplet,
                        schedule, use_triplets=use_triplets,
                    )
                    loss.backward()
                if use_stiffness:
                    pairs = sample_rows(
                        matches.stiffness_pairs, schedule.matched_examples_per_batch, generator
                    )
                    auxiliary = w.stiffness * stiffness_loss(
                        model, head, training_inputs, fibrosis_grades, log_stiffness, stiffness_scale, pairs
                    )
                    # Route stiffness gradients only to its head and the feedback writes.
                    gradients = torch.autograd.grad(auxiliary, auxiliary_parameters)
                    for parameter, gradient in zip(auxiliary_parameters, gradients, strict=True):
                        if parameter.grad is None:
                            parameter.grad = gradient
                        else:
                            parameter.grad.add_(gradient)
                optimizer.step()
    model.eval()
