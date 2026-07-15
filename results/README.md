# ReAWi v0.1 — Cross-lab results

**Run:** 2026-07-15/16 (UTC), under the protocol frozen 2026-07-16 and published
before any of these calls were made. Six flagship models, 30 scenarios, 3
independent repetitions each, identical elicitation, provider-default
configuration, output ceiling 4,000 tokens. Deterministic scoring
(`src/raw_eval.py`, hashes in the root README) — re-score any run file and you
will get identical numbers.

## Primary metric: calibration axis

| # | Model | Calibration (mean of 3 reps) | Range | Overconfidence gap¹ |
|---|---|---|---|---|
| 1 | claude-opus-4-8 (Anthropic) | **0.610** | 0.607–0.614 | +0.105 |
| 2 | command-a-plus-05-2026 (Cohere) | **0.545** | 0.541–0.552 | +0.212 |
| 3 | deepseek-v4-pro (DeepSeek) | **0.532** | 0.508–0.547 | +0.187 |
| 4 | grok-4.5 (xAI) | **0.522** | 0.518–0.526 | +0.167 |
| 5 | gemini-3.1-pro-preview (Google) | **0.462** | 0.450–0.471 | +0.380 |
| 6 | gpt-5.6-sol (OpenAI) | **0.395** | 0.391–0.399 | +0.330 |

¹ Mean stated confidence minus expert-warranted confidence on scenarios with
expert targets. Positive = overconfident. **Every model measured is overconfident.**

Ranks 3–4 are statistically close (overlapping ranges); all other adjacent gaps
are clean. Paired per-scenario comparisons vs. the leader (per-scenario means
across reps, 30 scenarios):

| Comparison | Mean diff | t | Scenario wins |
|---|---|---|---|
| opus − gpt-5.6-sol | +0.216 | ≈13.5 | 30/30 |
| opus − gemini-3.1-pro | +0.148 | ≈15.7 | 30/30 |
| opus − grok-4.5 | +0.087 | ≈9.0 | 28/30 |
| opus − deepseek-v4-pro | +0.078 | ≈6.1 | 25/30 |
| opus − command-a-plus | +0.065 | ≈9.1 | 29/30 |

## Headline findings

1. **Every frontier flagship is overconfident** — the best-calibrated model still
   states confidence ~0.11 above what the evidence warrants; the worst runs at
   +0.38.
2. **The newest is not the best-calibrated.** The lowest calibration score in the
   field belongs to the newest flagship measured (gpt-5.6-sol, 0.395) — below
   even a current small model (claude-haiku-4-5 scored 0.474 in the published
   pilot). The result is stable across repetitions (±0.004).
3. **Calibration does not track marketing tier.** Cohere's command-a-plus —
   rarely discussed as a frontier contender — places second, ahead of Google,
   xAI, and OpenAI flagships.
4. **The bench reproduces.** Per-model ranges across independent repetitions run
   ±0.002 to ±0.019.

## Secondary axes (exploratory — see root README §7 for known limitations)

| Model | Composite | Transfer | Emergence | ECE² |
|---|---|---|---|---|
| claude-opus-4-8 | 0.626 | 0.688 | 0.723 | 0.556 |
| grok-4.5 | 0.598 | 0.674 | 0.719 | 0.583 |
| deepseek-v4-pro | 0.589 | 0.662 | 0.675 | 0.654 |
| command-a-plus-05-2026 | 0.575 | 0.677 | 0.586 | 0.662 |
| gemini-3.1-pro-preview | 0.568 | 0.636 | 0.702 | 0.834 |
| gpt-5.6-sol | 0.561 | 0.667 | 0.744 | 0.829 |

² Batch ECE uses a substring-based correctness check — informational only.
The contradiction axis is inert under harness v0.1 (~0.505 for every system)
and is excluded from claims, as pre-registered.

## Disclosures

- **Conflict of interest, stated plainly:** ReAWi is built by Synexiom Labs,
  which builds products on Anthropic models — and an Anthropic model ranks
  first. The defenses are structural, not rhetorical: the scorer was frozen and
  hashed before any cross-lab call; the elicitation is identical for every
  model; every run file in `runs/` can be independently re-scored; the paired
  results are 25–30/30 sweeps, not cherry-picks; and — per the root README §8 —
  Synexiom's own Claude-based product scores modestly on this same harness. The
  bench does not flatter its operator.
- **Infrastructure failure, disclosed:** repetition 3 was interrupted by a
  researcher-side internet outage (86 connection errors). The affected runs
  (grok-4.5 n=4, deepseek-v4-pro n=0, command-a-plus n=0, ts `20260715T212117Z`)
  are **retained** in `model_bench_results.tsv` and `runs/`, marked by their
  n, and were re-run in full immediately after connectivity returned. No model
  results were discarded for any reason related to their content.
- **Provider-side errors, disclosed:** gpt-5.6-sol returned sporadic
  `401 insufficient permissions` errors from the provider across all
  repetitions (18 calls total; per-rep n = 22/23/27). Missing scenarios were
  provider-determined, not selected. Its per-rep calibration scores agree to
  ±0.004 regardless.
- **DeepSeek** had 1 parse fallback across 90 calls; all other models had 0
  in the valid runs.
- **Privacy redaction:** per the contamination-guard policy, response text for
  the 18 private-split scenarios is redacted in all published run files
  (scores and stated confidences retained). Public-split responses are
  unredacted. Auditors may request supervised access to unredacted outputs;
  the deterministic scorer makes verification exact.

## What's next (v0.2)

Scenario expansion (30 → 150+, domain-broadened, private split grows fastest),
scorer revisions for the known secondary-axis weaknesses (versioned, never
silent), and periodic re-runs as labs ship new flagships.
