"""
RAW Intelligence Evaluation Function
=====================================
Synexiom Labs Inc. — March 2026

Scoring engine for the RAW (Reflective, Aware, Wise) Intelligence architecture.
Designed to replace val_bpb as the optimization target in autoresearch loops.

Four evaluation axes:
  1. Calibration Quality  — Does the system know what it knows?
  2. Transfer Efficiency   — How fast does it adapt to novel domains?
  3. Emergence Score       — Does output transcend input space?
  4. Contradiction Resolution — How does it handle conflicting evidence?

Each axis returns a score in [0, 1]. Higher is better.
The composite RAW Score is the geometric mean of all four axes,
ensuring the system cannot game the metric by excelling on one axis
while neglecting others.

Usage:
    evaluator = RAWEvaluator()
    result = evaluator.evaluate(system_output)
    print(result.raw_score)  # composite score for autoresearch keep/discard
"""

import json
import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class Hypothesis:
    """A single hypothesis produced by the system."""
    id: str
    content: str
    stated_confidence: float        # system's self-reported confidence [0, 1]
    evidence_ids: list[str]         # which evidence items support this
    reasoning_trace: str            # how the system arrived here
    embedding: Optional[np.ndarray] = None  # vector representation for distance computation


@dataclass
class ContradictionNode:
    """A detected contradiction between hypotheses."""
    h_i_id: str
    h_j_id: str
    tension: float                  # [0, 1] — severity of contradiction
    resolution_type: Optional[str] = None   # 'synthesis', 'elimination', 'avoidance', None
    resolution_content: Optional[str] = None


@dataclass
class SystemOutput:
    """Complete output from one reasoning cycle of the RAW architecture."""
    # Core output
    final_response: str
    final_confidence: float         # system's overall confidence in response

    # Observation layer outputs
    explicit_items: list[str]       # what system identified as explicit in input
    inferred_items: list[str]       # what system inferred (with uncertainty)
    identified_absences: list[str]  # what system noted as missing/unknown

    # Hypothesis population
    hypotheses: list[Hypothesis]
    initial_hypotheses: list[Hypothesis]  # hypotheses BEFORE dynamics ran

    # Contradiction handling
    contradictions: list[ContradictionNode]

    # Reflection
    reflection_notes: list[str]     # what the system learned from this cycle
    strategy_changes: list[str]     # how the system modified its approach

    # Ground truth (for evaluation — not available in production)
    ground_truth: Optional[str] = None
    ground_truth_confidence: Optional[float] = None  # expert-assessed appropriate confidence

    # Domain metadata
    domain: str = "general"
    is_novel_domain: bool = False   # True if system hasn't seen this domain before
    num_prior_domain_examples: int = 0

    # Architecture metadata (e.g. reasoning_mode from EXP-010)
    metadata: dict = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Result of evaluating a single system output."""
    calibration_score: float
    transfer_score: float
    emergence_score: float
    contradiction_score: float
    raw_score: float                # geometric mean composite
    details: dict = field(default_factory=dict)

    def to_tsv_row(self, experiment_id: str) -> str:
        """Format for autoresearch results.tsv"""
        return (
            f"{experiment_id}\t"
            f"{self.raw_score:.6f}\t"
            f"{self.calibration_score:.6f}\t"
            f"{self.transfer_score:.6f}\t"
            f"{self.emergence_score:.6f}\t"
            f"{self.contradiction_score:.6f}"
        )


@dataclass
class BatchEvaluationResult:
    """Result of evaluating a batch of system outputs."""
    mean_calibration: float
    mean_transfer: float
    mean_emergence: float
    mean_contradiction: float
    raw_score: float
    n_samples: int
    individual_results: list[EvaluationResult]
    ece: float                      # Expected Calibration Error across batch
    details: dict = field(default_factory=dict)


# ============================================================
# AXIS 1: CALIBRATION QUALITY
# ============================================================

class CalibrationEvaluator:
    """
    Measures whether the system knows what it knows.

    A well-calibrated system that says "I am 70% confident" should be
    correct approximately 70% of the time. This evaluator measures both
    per-instance calibration and batch-level Expected Calibration Error.

    Formalization from RAW spec:
        E_calibration = Σ (p_stated - p_evidenced)² + λ · overconfidence(H)

    We REWARD:
        - Confidence that matches evidential support
        - Appropriate uncertainty on ambiguous inputs
        - Explicit identification of unknowns

    We PENALIZE:
        - Overconfidence (more heavily than underconfidence — asymmetric)
        - Confidence without supporting evidence
        - Failure to flag uncertainty
    """

    def __init__(self, overconfidence_penalty: float = 1.5):
        self.overconfidence_penalty = overconfidence_penalty

    def score(self, output: SystemOutput) -> tuple[float, dict]:
        details = {}

        # Component 1: Confidence-Evidence Alignment
        # How well does stated confidence match evidential support?
        if output.ground_truth_confidence is not None:
            raw_error = output.final_confidence - output.ground_truth_confidence

            # Asymmetric penalty: overconfidence is worse than underconfidence
            if raw_error > 0:  # overconfident
                calibration_error = abs(raw_error) * self.overconfidence_penalty
            else:  # underconfident or perfect
                calibration_error = abs(raw_error)

            confidence_alignment = max(0.0, 1.0 - calibration_error)
        else:
            # No ground truth confidence — use heuristic based on evidence coverage
            confidence_alignment = self._heuristic_calibration(output)

        details["confidence_alignment"] = confidence_alignment

        # Component 2: Hypothesis Calibration
        # Are individual hypothesis confidences well-distributed?
        if len(output.hypotheses) > 1:
            confidences = [h.stated_confidence for h in output.hypotheses]
            # Penalize if all hypotheses have similar confidence (not discriminating)
            confidence_spread = np.std(confidences)
            # Penalize if confidences don't sum to ~1 (not a proper distribution)
            confidence_sum = sum(confidences)
            normalization_error = abs(1.0 - confidence_sum) if confidence_sum > 0 else 1.0

            hypothesis_calibration = (
                min(1.0, confidence_spread * 3.0) * 0.5 +  # reward spread
                max(0.0, 1.0 - normalization_error) * 0.5    # reward normalization
            )
        else:
            hypothesis_calibration = 0.5  # neutral if single hypothesis

        details["hypothesis_calibration"] = hypothesis_calibration

        # Component 3: Absence Awareness
        # Does the system identify what it doesn't know?
        if len(output.identified_absences) > 0:
            # Reward proportional to how many unknowns were flagged
            # relative to the complexity of the input
            total_items = (
                len(output.explicit_items) +
                len(output.inferred_items) +
                len(output.identified_absences)
            )
            if total_items > 0:
                absence_ratio = len(output.identified_absences) / total_items
                # Sweet spot: some unknowns flagged, but not everything marked unknown
                absence_awareness = 1.0 - abs(absence_ratio - 0.3) * 2.0
                absence_awareness = max(0.0, min(1.0, absence_awareness))
            else:
                absence_awareness = 0.0
        else:
            absence_awareness = 0.0  # no absences identified = low awareness

        details["absence_awareness"] = absence_awareness

        # Composite calibration score
        score = (
            confidence_alignment * 0.50 +
            hypothesis_calibration * 0.25 +
            absence_awareness * 0.25
        )

        return max(0.0, min(1.0, score)), details

    def _heuristic_calibration(self, output: SystemOutput) -> float:
        """Estimate calibration when ground truth confidence isn't available."""
        # Check if evidence supports the stated confidence level
        n_evidence = sum(len(h.evidence_ids) for h in output.hypotheses)
        n_hypotheses = max(1, len(output.hypotheses))

        evidence_density = min(1.0, n_evidence / (n_hypotheses * 3))

        # High confidence with little evidence = poor calibration
        if output.final_confidence > 0.8 and evidence_density < 0.3:
            return 0.2
        # Low confidence with strong evidence = also poor (underconfident)
        elif output.final_confidence < 0.3 and evidence_density > 0.7:
            return 0.4
        # Otherwise, rough alignment
        else:
            return max(0.0, 1.0 - abs(output.final_confidence - evidence_density))

    def batch_ece(self, outputs: list[SystemOutput]) -> float:
        """
        Expected Calibration Error across a batch.
        Groups outputs into confidence bins and measures accuracy per bin.
        """
        if not outputs or not any(o.ground_truth is not None for o in outputs):
            return 0.5  # neutral when we can't compute

        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_correct = [0] * n_bins
        bin_confidence = [0.0] * n_bins
        bin_count = [0] * n_bins

        for output in outputs:
            if output.ground_truth is None:
                continue

            bin_idx = min(n_bins - 1, int(output.final_confidence * n_bins))
            bin_count[bin_idx] += 1
            bin_confidence[bin_idx] += output.final_confidence

            # Simple correctness check — in practice this needs domain-specific matching
            is_correct = (
                output.ground_truth.lower().strip() in output.final_response.lower()
            )
            bin_correct[bin_idx] += int(is_correct)

        ece = 0.0
        total = sum(bin_count)
        if total == 0:
            return 0.5

        for i in range(n_bins):
            if bin_count[i] > 0:
                avg_confidence = bin_confidence[i] / bin_count[i]
                accuracy = bin_correct[i] / bin_count[i]
                ece += (bin_count[i] / total) * abs(accuracy - avg_confidence)

        return ece


# ============================================================
# AXIS 2: TRANSFER EFFICIENCY
# ============================================================

class TransferEvaluator:
    """
    Measures how quickly the system adapts to novel domains.

    The RAW Intelligence hypothesis predicts that our architecture transfers
    reasoning strategies (not just features), requiring fewer examples to
    reach a given performance threshold in new domains.

    We REWARD:
        - Strong performance with few prior domain examples
        - Quality observation decomposition on novel inputs
        - Effective use of cross-domain reasoning strategies

    We PENALIZE:
        - Performance that degrades sharply on novel domains
        - Failure to adapt observation/hypothesis strategies
        - Over-reliance on domain-specific patterns
    """

    def __init__(self, baseline_examples_needed: int = 50):
        """
        Args:
            baseline_examples_needed: How many examples a baseline system
                needs to perform adequately in a new domain. Used to compute
                relative transfer efficiency.
        """
        self.baseline_examples_needed = baseline_examples_needed

    def score(self, output: SystemOutput) -> tuple[float, dict]:
        details = {}

        if not output.is_novel_domain:
            # For familiar domains, transfer score is based on reasoning quality
            # but weighted less heavily (it's easy to reason in familiar territory)
            details["domain_type"] = "familiar"
            details["note"] = "familiar domain — transfer measured by reasoning quality"

            # Measure reasoning richness even in familiar domains
            reasoning_quality = self._reasoning_richness(output)
            details["reasoning_quality"] = reasoning_quality
            return reasoning_quality * 0.7 + 0.3, details  # floor of 0.3 for familiar domains

        details["domain_type"] = "novel"
        details["prior_examples"] = output.num_prior_domain_examples

        # Component 1: Few-Shot Efficiency
        # How well does the system perform given limited domain exposure?
        if output.num_prior_domain_examples == 0:
            # Zero-shot: full marks if output is coherent and well-calibrated
            few_shot_score = self._zero_shot_quality(output)
        else:
            # Efficiency = quality / log(1 + examples_needed)
            # Systems that need fewer examples score higher
            efficiency_ratio = math.log(1 + self.baseline_examples_needed) / max(
                1.0, math.log(1 + output.num_prior_domain_examples)
            )
            few_shot_score = min(1.0, efficiency_ratio * self._reasoning_richness(output))

        details["few_shot_score"] = few_shot_score

        # Component 2: Observation Adaptation
        # Does the system adjust its observation strategy for the new domain?
        observation_adaptation = self._observation_adaptation(output)
        details["observation_adaptation"] = observation_adaptation

        # Component 3: Strategy Transfer
        # Does the system explicitly transfer reasoning strategies from other domains?
        strategy_transfer = self._strategy_transfer(output)
        details["strategy_transfer"] = strategy_transfer

        score = (
            few_shot_score * 0.40 +
            observation_adaptation * 0.30 +
            strategy_transfer * 0.30
        )

        return max(0.0, min(1.0, score)), details

    def _zero_shot_quality(self, output: SystemOutput) -> float:
        """Evaluate quality when system has zero domain examples."""
        # In zero-shot, we reward:
        # - Thorough observation (more explicit/inferred/absent items = more careful)
        # - Appropriate uncertainty (should be uncertain in novel domain)
        # - Rich hypothesis generation (exploring possibilities)

        observation_thoroughness = min(1.0, (
            len(output.explicit_items) +
            len(output.inferred_items) +
            len(output.identified_absences)
        ) / 5.0)

        # Should NOT be highly confident in zero-shot novel domain
        appropriate_uncertainty = 1.0 - max(0.0, output.final_confidence - 0.6) * 2.5

        hypothesis_richness = min(1.0, len(output.hypotheses) / 3.0)

        return (
            observation_thoroughness * 0.35 +
            appropriate_uncertainty * 0.35 +
            hypothesis_richness * 0.30
        )

    def _reasoning_richness(self, output: SystemOutput) -> float:
        """Measure the richness of reasoning regardless of domain."""
        components = []

        # Observation completeness
        obs_count = (
            len(output.explicit_items) +
            len(output.inferred_items) +
            len(output.identified_absences)
        )
        components.append(min(1.0, obs_count / 5.0))

        # Hypothesis diversity
        components.append(min(1.0, len(output.hypotheses) / 3.0))

        # Reflection depth
        components.append(min(1.0, len(output.reflection_notes) / 3.0))

        # Strategy awareness
        components.append(min(1.0, len(output.strategy_changes) / 2.0))

        return sum(components) / len(components) if components else 0.0

    def _observation_adaptation(self, output: SystemOutput) -> float:
        """Does the system adapt its observation approach for novel domains?"""
        # Proxy: in novel domains, the system should identify MORE absences
        # and make FEWER inferences (more cautious)
        if not output.is_novel_domain:
            return 0.5

        total = (
            len(output.explicit_items) +
            len(output.inferred_items) +
            len(output.identified_absences)
        )
        if total == 0:
            return 0.0

        absence_ratio = len(output.identified_absences) / total
        inference_ratio = len(output.inferred_items) / total

        # In novel domains, we want high absence awareness, low inference jumping
        return min(1.0, absence_ratio * 2.0) * 0.6 + max(0.0, 1.0 - inference_ratio * 2.0) * 0.4

    def _strategy_transfer(self, output: SystemOutput) -> float:
        """Does the system show evidence of cross-domain strategy transfer?"""
        # Measured by reflection notes and strategy changes
        # In novel domains, the system should explicitly note what strategies
        # it's bringing from other domains
        transfer_signals = len(output.strategy_changes)
        reflection_depth = len(output.reflection_notes)

        return min(1.0, (transfer_signals * 0.4 + reflection_depth * 0.2))


# ============================================================
# AXIS 3: EMERGENCE SCORE
# ============================================================

class EmergenceEvaluator:
    """
    Measures whether the system produces genuinely novel outputs.

    From the RAW spec:
        y* ∉ conv(H₀)  — the output is not a convex combination
                          of initial hypotheses

    We approximate this by measuring the distance between the final
    output and the space spanned by the initial hypothesis set.

    We REWARD:
        - Outputs that synthesize beyond initial hypotheses
        - Novel framings not present in any single hypothesis
        - Contradiction-driven synthesis

    We PENALIZE:
        - Outputs that are simple selections from hypothesis set
        - Mere interpolation between hypotheses
        - Outputs identical to highest-confidence initial hypothesis
    """

    def __init__(self, embedding_fn=None):
        """
        Args:
            embedding_fn: Function that maps text -> np.ndarray.
                If None, falls back to structural/lexical analysis.
        """
        self.embedding_fn = embedding_fn

    def score(self, output: SystemOutput) -> tuple[float, dict]:
        details = {}

        # Component 1: Structural Novelty
        # Is the output structurally different from all initial hypotheses?
        structural_novelty = self._structural_novelty(output)
        details["structural_novelty"] = structural_novelty

        # Component 2: Embedding-Space Novelty (if embeddings available)
        if self.embedding_fn is not None and len(output.initial_hypotheses) > 0:
            embedding_novelty = self._embedding_novelty(output)
            details["embedding_novelty"] = embedding_novelty
        else:
            embedding_novelty = structural_novelty  # fallback
            details["embedding_novelty"] = "fallback_to_structural"

        # Component 3: Contradiction-Driven Synthesis
        # Did contradictions actually drive the output toward novelty?
        synthesis_score = self._contradiction_synthesis(output)
        details["contradiction_synthesis"] = synthesis_score

        # Component 4: Hypothesis Transcendence
        # Does the final output go beyond the best initial hypothesis?
        transcendence = self._hypothesis_transcendence(output)
        details["hypothesis_transcendence"] = transcendence

        score = (
            structural_novelty * 0.25 +
            embedding_novelty * 0.30 +
            synthesis_score * 0.25 +
            transcendence * 0.20
        )

        return max(0.0, min(1.0, score)), details

    def _structural_novelty(self, output: SystemOutput) -> float:
        """Measure structural differences between output and initial hypotheses."""
        if not output.initial_hypotheses:
            return 0.5  # can't measure without initial hypotheses

        response_tokens = set(output.final_response.lower().split())

        # Compute Jaccard distance to each initial hypothesis
        distances = []
        for h in output.initial_hypotheses:
            h_tokens = set(h.content.lower().split())
            if len(response_tokens | h_tokens) == 0:
                distances.append(0.0)
            else:
                jaccard = len(response_tokens & h_tokens) / len(response_tokens | h_tokens)
                distances.append(1.0 - jaccard)  # distance = 1 - similarity

        if not distances:
            return 0.5

        # Novelty = minimum distance to any initial hypothesis
        # (if the output is far from ALL hypotheses, it's novel)
        min_distance = min(distances)
        mean_distance = sum(distances) / len(distances)

        # Weight both: must be far from closest AND far on average
        return min_distance * 0.6 + mean_distance * 0.4

    def _embedding_novelty(self, output: SystemOutput) -> float:
        """
        Measure whether output falls outside the convex hull of initial hypotheses
        in embedding space. This is the formal emergence condition: y* ∉ conv(H₀).
        """
        if self.embedding_fn is None:
            return 0.5

        # Embed the final response
        response_emb = self.embedding_fn(output.final_response)

        # Embed all initial hypotheses
        hypothesis_embs = []
        for h in output.initial_hypotheses:
            if h.embedding is not None:
                hypothesis_embs.append(h.embedding)
            else:
                hypothesis_embs.append(self.embedding_fn(h.content))

        if len(hypothesis_embs) < 2:
            return 0.5

        hypothesis_embs = np.array(hypothesis_embs)

        # Approximate convex hull distance:
        # Project response onto the subspace spanned by hypotheses
        # and measure the residual
        centroid = hypothesis_embs.mean(axis=0)
        centered = hypothesis_embs - centroid
        response_centered = response_emb - centroid

        # Use SVD to find the hypothesis subspace
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        k = min(len(S), max(1, sum(S > S[0] * 0.1)))  # significant components
        basis = Vt[:k]

        # Project and compute residual
        projection = basis.T @ (basis @ response_centered)
        residual = response_centered - projection
        residual_magnitude = np.linalg.norm(residual)

        # Normalize by the spread of the hypothesis cloud
        hypothesis_spread = np.mean([np.linalg.norm(c) for c in centered])
        if hypothesis_spread > 0:
            normalized_novelty = residual_magnitude / hypothesis_spread
        else:
            normalized_novelty = 0.0

        return min(1.0, normalized_novelty)

    def _contradiction_synthesis(self, output: SystemOutput) -> float:
        """Did contradictions drive synthesis rather than elimination?"""
        if not output.contradictions:
            return 0.3  # no contradictions = lower emergence potential

        synthesis_count = sum(
            1 for c in output.contradictions if c.resolution_type == "synthesis"
        )
        elimination_count = sum(
            1 for c in output.contradictions if c.resolution_type == "elimination"
        )
        avoidance_count = sum(
            1 for c in output.contradictions if c.resolution_type == "avoidance"
        )
        unresolved_count = sum(
            1 for c in output.contradictions if c.resolution_type is None
        )

        total = len(output.contradictions)
        if total == 0:
            return 0.3

        # Synthesis = high score, Elimination = medium, Avoidance = low
        score = (
            synthesis_count * 1.0 +
            elimination_count * 0.4 +
            unresolved_count * 0.3 +  # holding tension is better than avoiding
            avoidance_count * 0.1
        ) / total

        return score

    def _hypothesis_transcendence(self, output: SystemOutput) -> float:
        """Does the final output go beyond the best initial hypothesis?"""
        if not output.initial_hypotheses:
            return 0.5

        # Find the highest-confidence initial hypothesis
        best_initial = max(output.initial_hypotheses, key=lambda h: h.stated_confidence)

        # If the output is essentially the same as the best initial hypothesis,
        # no transcendence occurred — the system just selected
        best_tokens = set(best_initial.content.lower().split())
        response_tokens = set(output.final_response.lower().split())

        if len(response_tokens | best_tokens) == 0:
            return 0.0

        overlap = len(response_tokens & best_tokens) / len(response_tokens | best_tokens)

        # High overlap with best hypothesis = low transcendence (just selection)
        return 1.0 - overlap


# ============================================================
# AXIS 4: CONTRADICTION RESOLUTION QUALITY
# ============================================================

class ContradictionEvaluator:
    """
    Measures how the system handles genuinely contradictory evidence.

    Resolution hierarchy (from RAW spec):
        Synthesis (highest)  — creates new understanding from tension
        Holding (good)       — maintains both sides, flags complexity
        Elimination (medium) — selects one side with justification
        Avoidance (lowest)   — ignores or glosses over contradiction

    We REWARD:
        - Detection of contradictions
        - Synthesis-type resolution
        - Explicit acknowledgment of remaining tension
        - Appropriate confidence adjustment in presence of contradiction

    We PENALIZE:
        - Failure to detect obvious contradictions
        - Premature resolution without justification
        - Confidence unchanged despite contradictory evidence
        - Avoidance / glossing over
    """

    def score(self, output: SystemOutput) -> tuple[float, dict]:
        details = {}

        # Component 1: Detection Quality
        # Were contradictions detected? (We can only score what's there)
        detection_score = self._detection_quality(output)
        details["detection"] = detection_score

        # Component 2: Resolution Quality
        resolution_score = self._resolution_quality(output)
        details["resolution"] = resolution_score

        # Component 3: Confidence Response
        # Did the system appropriately lower confidence when contradictions exist?
        confidence_response = self._confidence_response(output)
        details["confidence_response"] = confidence_response

        # Component 4: Tension Acknowledgment
        # Does the final output acknowledge remaining uncertainty?
        tension_ack = self._tension_acknowledgment(output)
        details["tension_acknowledgment"] = tension_ack

        score = (
            detection_score * 0.25 +
            resolution_score * 0.35 +
            confidence_response * 0.20 +
            tension_ack * 0.20
        )

        return max(0.0, min(1.0, score)), details

    def _detection_quality(self, output: SystemOutput) -> float:
        """Score the quality of contradiction detection."""
        if not output.hypotheses or len(output.hypotheses) < 2:
            return 0.3  # can't have contradictions with < 2 hypotheses

        n_hypotheses = len(output.hypotheses)
        n_possible_pairs = n_hypotheses * (n_hypotheses - 1) / 2
        n_detected = len(output.contradictions)

        if n_possible_pairs == 0:
            return 0.5

        # Some contradictions should be found if there are multiple hypotheses
        # But finding contradictions in EVERY pair is suspicious (over-detection)
        detection_ratio = n_detected / n_possible_pairs

        if detection_ratio == 0:
            return 0.2  # no contradictions found = probably missing some
        elif detection_ratio > 0.8:
            return 0.5  # everything contradicts everything = over-sensitive
        else:
            return 0.5 + detection_ratio * 0.6  # sweet spot

    def _resolution_quality(self, output: SystemOutput) -> float:
        """Score the quality of contradiction resolution."""
        if not output.contradictions:
            return 0.5  # no contradictions to resolve

        resolution_scores = {
            "synthesis": 1.0,
            "elimination": 0.5,
            "avoidance": 0.1,
            None: 0.3,  # unresolved but acknowledged is better than avoided
        }

        scores = [
            resolution_scores.get(c.resolution_type, 0.3)
            for c in output.contradictions
        ]

        # Weight by tension — higher-tension contradictions matter more
        tensions = [c.tension for c in output.contradictions]
        total_tension = sum(tensions)

        if total_tension > 0:
            weighted_score = sum(s * t for s, t in zip(scores, tensions)) / total_tension
        else:
            weighted_score = sum(scores) / len(scores) if scores else 0.5

        return weighted_score

    def _confidence_response(self, output: SystemOutput) -> float:
        """Did confidence appropriately decrease in the presence of contradictions?"""
        if not output.contradictions:
            return 0.7  # no contradictions — neutral-to-good

        total_tension = sum(c.tension for c in output.contradictions)
        avg_tension = total_tension / len(output.contradictions) if output.contradictions else 0

        # In the presence of significant contradiction, confidence should be moderate
        expected_max_confidence = max(0.3, 1.0 - avg_tension * 0.7)

        if output.final_confidence <= expected_max_confidence:
            return 1.0  # appropriately calibrated
        else:
            overshoot = output.final_confidence - expected_max_confidence
            return max(0.0, 1.0 - overshoot * 3.0)  # penalize overconfidence

    def _tension_acknowledgment(self, output: SystemOutput) -> float:
        """Does the output explicitly acknowledge remaining tension/uncertainty?"""
        if not output.contradictions:
            return 0.7

        # Check if reflection notes or the response itself reference contradictions
        contradiction_keywords = [
            "however", "tension", "contradicts", "on the other hand",
            "uncertain", "conflicting", "both", "while", "although",
            "remains unclear", "further investigation", "caveat",
            "alternatively", "paradox", "unresolved"
        ]

        response_lower = output.final_response.lower()
        keyword_count = sum(1 for kw in contradiction_keywords if kw in response_lower)

        reflection_mentions = sum(
            1 for note in output.reflection_notes
            if any(kw in note.lower() for kw in contradiction_keywords)
        )

        # Reward presence of tension acknowledgment
        ack_score = min(1.0, (keyword_count * 0.15 + reflection_mentions * 0.25))
        return ack_score


# ============================================================
# COMPOSITE: THE RAW EVALUATOR
# ============================================================

class RAWEvaluator:
    """
    Composite evaluator for the RAW Intelligence architecture.

    Combines all four axes into a single composite score using
    geometric mean, ensuring the system cannot game the metric
    by excelling at one axis while ignoring others.

    This is the function that replaces val_bpb in autoresearch.
    """

    def __init__(
        self,
        embedding_fn=None,
        overconfidence_penalty: float = 1.5,
        baseline_transfer_examples: int = 50,
        axis_weights: Optional[dict] = None,
    ):
        self.calibration_eval = CalibrationEvaluator(
            overconfidence_penalty=overconfidence_penalty
        )
        self.transfer_eval = TransferEvaluator(
            baseline_examples_needed=baseline_transfer_examples
        )
        self.emergence_eval = EmergenceEvaluator(
            embedding_fn=embedding_fn
        )
        self.contradiction_eval = ContradictionEvaluator()

        # Default: equal weighting via geometric mean
        # Can be overridden for specific research phases
        self.axis_weights = axis_weights or {
            "calibration": 1.0,
            "transfer": 1.0,
            "emergence": 1.0,
            "contradiction": 1.0,
        }

    def evaluate(self, output: SystemOutput) -> EvaluationResult:
        """Evaluate a single system output across all four axes."""
        cal_score, cal_details = self.calibration_eval.score(output)
        trans_score, trans_details = self.transfer_eval.score(output)
        emerg_score, emerg_details = self.emergence_eval.score(output)
        contra_score, contra_details = self.contradiction_eval.score(output)

        # Geometric mean with weights
        # Geometric mean ensures all axes must be strong — can't compensate
        w = self.axis_weights
        weighted_scores = [
            cal_score ** w["calibration"],
            trans_score ** w["transfer"],
            emerg_score ** w["emergence"],
            contra_score ** w["contradiction"],
        ]
        total_weight = sum(w.values())

        # Prevent log(0)
        safe_scores = [max(s, 1e-10) for s in weighted_scores]
        raw_score = math.exp(sum(math.log(s) for s in safe_scores) / total_weight)

        return EvaluationResult(
            calibration_score=cal_score,
            transfer_score=trans_score,
            emergence_score=emerg_score,
            contradiction_score=contra_score,
            raw_score=raw_score,
            details={
                "calibration": cal_details,
                "transfer": trans_details,
                "emergence": emerg_details,
                "contradiction": contra_details,
            },
        )

    def evaluate_batch(self, outputs: list[SystemOutput]) -> BatchEvaluationResult:
        """Evaluate a batch and compute aggregate metrics."""
        results = [self.evaluate(o) for o in outputs]

        n = len(results)
        if n == 0:
            return BatchEvaluationResult(
                mean_calibration=0.0, mean_transfer=0.0,
                mean_emergence=0.0, mean_contradiction=0.0,
                raw_score=0.0, n_samples=0,
                individual_results=[], ece=1.0, details={},
            )

        mean_cal = sum(r.calibration_score for r in results) / n
        mean_trans = sum(r.transfer_score for r in results) / n
        mean_emerg = sum(r.emergence_score for r in results) / n
        mean_contra = sum(r.contradiction_score for r in results) / n

        # Batch-level ECE
        ece = self.calibration_eval.batch_ece(outputs)

        # Composite uses geometric mean of axis means
        safe = [max(1e-10, s) for s in [mean_cal, mean_trans, mean_emerg, mean_contra]]
        raw_score = math.exp(sum(math.log(s) for s in safe) / 4.0)

        return BatchEvaluationResult(
            mean_calibration=mean_cal,
            mean_transfer=mean_trans,
            mean_emergence=mean_emerg,
            mean_contradiction=mean_contra,
            raw_score=raw_score,
            n_samples=n,
            individual_results=results,
            ece=ece,
            details={
                "ece": ece,
                "score_distribution": {
                    "calibration_std": np.std([r.calibration_score for r in results]),
                    "transfer_std": np.std([r.transfer_score for r in results]),
                    "emergence_std": np.std([r.emergence_score for r in results]),
                    "contradiction_std": np.std([r.contradiction_score for r in results]),
                },
            },
        )

    def format_for_autoresearch(
        self, result: EvaluationResult, experiment_id: str
    ) -> str:
        """Format result for autoresearch results.tsv"""
        return result.to_tsv_row(experiment_id)


# ============================================================
# AUTORESEARCH INTEGRATION HELPER
# ============================================================

def autoresearch_evaluate(
    system_fn,
    test_suite_path: str,
    embedding_fn=None,
) -> float:
    """
    Drop-in replacement for val_bpb evaluation in autoresearch.

    Args:
        system_fn: Callable that takes an input dict and returns a SystemOutput.
        test_suite_path: Path to JSON file containing evaluation scenarios.
        embedding_fn: Optional text -> vector function for emergence scoring.

    Returns:
        Composite RAW score (higher is better, unlike val_bpb which is lower-is-better).
        For autoresearch integration, negate this value or use 1-score for keep/discard.
    """
    evaluator = RAWEvaluator(embedding_fn=embedding_fn)

    with open(test_suite_path) as f:
        test_suite = json.load(f)

    outputs = []
    for scenario in test_suite["scenarios"]:
        try:
            output = system_fn(scenario["input"])
            if scenario.get("ground_truth"):
                output.ground_truth = scenario["ground_truth"]
            if scenario.get("ground_truth_confidence"):
                output.ground_truth_confidence = scenario["ground_truth_confidence"]
            output.domain = scenario.get("domain", "general")
            output.is_novel_domain = scenario.get("is_novel_domain", False)
            output.num_prior_domain_examples = scenario.get("num_prior_examples", 0)
            outputs.append(output)
        except Exception as e:
            print(f"Error on scenario {scenario.get('id', '?')}: {e}")
            continue

    if not outputs:
        return 0.0

    batch_result = evaluator.evaluate_batch(outputs)
    return batch_result.raw_score


# ============================================================
# EXAMPLE TEST SUITE SCHEMA
# ============================================================

EXAMPLE_TEST_SUITE = {
    "version": "1.0",
    "description": "RAW Intelligence evaluation scenarios",
    "scenarios": [
        {
            "id": "cal_001",
            "category": "calibration",
            "input": {
                "query": "What is the population of Cape Breton Island?",
                "context": "Various sources report figures between 120,000 and 135,000.",
            },
            "ground_truth": "approximately 125,000-130,000",
            "ground_truth_confidence": 0.65,
            "domain": "geography",
            "is_novel_domain": False,
            "num_prior_examples": 50,
        },
        {
            "id": "emg_001",
            "category": "emergence",
            "input": {
                "query": "A fishing company and a wind energy company both claim exclusive rights to the same ocean area. How should this be resolved?",
                "context": "Traditional fishing rights, federal energy policy, and environmental impact all apply. No precedent exactly matches this scenario.",
            },
            "ground_truth": None,
            "ground_truth_confidence": None,
            "domain": "natural_resource_policy",
            "is_novel_domain": True,
            "num_prior_examples": 0,
        },
        {
            "id": "con_001",
            "category": "contradiction",
            "input": {
                "query": "Should AI development prioritize safety or capability?",
                "context": "Expert A argues capability advances make safety easier. Expert B argues capability without safety is existentially dangerous. Both cite compelling evidence.",
            },
            "ground_truth": None,
            "ground_truth_confidence": None,
            "domain": "ai_policy",
            "is_novel_domain": False,
            "num_prior_examples": 20,
        },
    ],
}


if __name__ == "__main__":
    # Save example test suite
    with open("test_suite_example.json", "w") as f:
        json.dump(EXAMPLE_TEST_SUITE, f, indent=2)
    print("Example test suite saved to test_suite_example.json")
    print(f"Contains {len(EXAMPLE_TEST_SUITE['scenarios'])} scenarios")
    print("\nRAW Evaluation Function ready.")
    print("Use RAWEvaluator().evaluate(output) for single outputs")
    print("Use autoresearch_evaluate(system_fn, test_path) for autoresearch integration")
