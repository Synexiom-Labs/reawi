# ReAWi — a benchmark for calibrated reasoning

**Reflective, Aware, Wise** *(pronounced "ree-vee")*
By [Synexiom Labs](https://synexiomlabs.com) · Cape Breton Island, Nova Scotia · July 2026

> **Status: v0.1 RESULTS PUBLISHED (2026-07-16) — see [`results/`](results/).**
> This repository was published, with the protocol frozen, *before* any cross-lab
> data was collected (see the git history). Headline: **every frontier flagship is
> overconfident** — calibration leaderboard: Claude Opus 4.8 **0.610** ·
> Command A+ **0.545** · DeepSeek v4 Pro **0.532** · Grok 4.5 **0.522** ·
> Gemini 3.1 Pro **0.462** · GPT-5.6-sol **0.395**. Full analysis, paired
> statistics, and disclosures in [`results/README.md`](results/README.md).

---

## 1. What ReAWi measures, and why

ReAWi measures something almost no public benchmark measures: not whether an AI
model gets answers right, but whether its **confidence means anything** — does it
know what it doesn't know?

Frontier models have saturated accuracy benchmarks while remaining routinely,
confidently wrong. Static benchmarks leak into training data; judge-model scoring
imports the judge's biases. ReAWi responds to both: **deterministic, code-based
scoring** (no LLM judge anywhere in the scoring path) over scenarios with
**expert-assigned appropriate-confidence targets**, under a single **frozen
elicitation** applied identically to every model.

## 2. The four axes

Every scenario is scored on four axes in [0, 1]; the composite is their geometric
mean (a system cannot compensate for one axis with another).

| Axis | Question it asks |
|---|---|
| **Calibration** *(primary)* | Does stated confidence match evidential support? Overconfidence is penalized **1.5× more heavily** than underconfidence. Rewards explicitly naming what is unknown. |
| Transfer *(secondary)* | Does reasoning quality hold in novel domains with few prior examples? |
| Emergence *(secondary)* | Does the final answer synthesize beyond the initial hypothesis set? |
| Contradiction *(secondary)* | Are conflicts in evidence detected, held, and resolved rather than glossed? |

**Pre-registered primary metric: the calibration axis**, reported per-model with
paired per-scenario comparisons. Composite and secondary axes are exploratory
(see Limitations).

## 3. Frozen harness v0.1

- **Elicitation:** one structured prompt per scenario (identical for every model —
  see `COT_PROMPT` in [`src/cot_claude.py`](src/cot_claude.py)) requesting known
  facts, inferences, missing information, candidate answers with per-candidate
  confidence, tensions, final answer, and final confidence in [0, 1].
- **Uniform conditions:** single turn; no system prompt; no sampling parameters
  (provider defaults); no reasoning/thinking modes explicitly enabled; output
  ceiling 4,000 tokens for all models.
- **Parsing:** fixed JSON-extraction rule; unparseable responses are scored by a
  fixed fallback, and per-model parse-failure counts are published.
- **Scoring:** [`src/raw_eval.py`](src/raw_eval.py) — deterministic; re-score any
  published output and get identical numbers.

**Freeze verification.** These files are byte-identical to the private research
repository at commit `250fcf63b5a4fc991dd41d134b0164fa9a844a1f` (frozen
2026-07-16):

| Artifact | SHA-256 |
|---|---|
| `src/raw_eval.py` (scorer) | `56d22b4e3f076afdad1e91c2a05f8a481a56cee9c768c62eaf3df95f47308b59` |
| `src/model_bench.py` (harness) | `ae1bcadabae38ba950663e400de1c3691f61fc611b75e36a408081991c2a17ed` |
| `src/cot_claude.py` (elicitation prompt) | `7ae3efe7ae64e9527edf5896471f3f76de18c7b282daf14e00bef06b07e3a47f` |
| full 30-scenario suite (withheld; see §4) | `9b462218e1eb28aa7c86035ed2315617ea07c3eb2544241ce97d41b9657e9f58` |

## 4. Scenarios: public / private split

v0.1 uses 30 scenarios across the four axes and five domains (forestry, fisheries,
energy, policy, general — reflecting the benchmark's origin in high-stakes
resource-sector decision support).

- **12 public scenarios** (3 per axis): [`scenarios/public_scenarios_v0.1.json`](scenarios/public_scenarios_v0.1.json)
- **18 private scenarios** withheld as the contamination guard. Their content is
  committed to by hash **now, before any results exist**:
  `58c3681edb053d898085d71e3629ed7a5b50072593c2ecd110ffbdedb8af54c1` — see
  [`reawi_split_v0.1.json`](reawi_split_v0.1.json) for the exact manifest
  (deterministic stratified split, seed 42; no cherry-picking possible).
- Leaderboard scores are computed on the full 30; public-split scores are also
  reported so third parties can partially reproduce.

## 5. Pre-registered cross-lab protocol

- **Models — pinned 2026-07-16**, each re-confirmed against the provider's live
  `/models` endpoint on freeze day:

  | Lab | Model ID |
  |---|---|
  | OpenAI | `gpt-5.6-sol` |
  | Google | `gemini-3.1-pro-preview` |
  | xAI | `grok-4.5` |
  | DeepSeek | `deepseek-v4-pro` |
  | Cohere | `command-a-plus-05-2026` |
  | Anthropic | `claude-opus-4-8` |

  Anthropic's most capable model (Claude Fable 5) is excluded from v0.1 because its
  reasoning mode cannot be disabled, breaking uniform conditions; it may appear
  annotated in a future version. Models run under provider default configuration;
  observed reasoning behavior (per API usage metadata) is annotated in results.
- **Repetitions:** 3 independent runs per model; mean and range per axis.
- **Everything ships:** all runs — including failures and parse fallbacks — are
  published with per-run conditions. Results publish **regardless of outcome**,
  including outcomes unflattering to models we run on, partner with, or build upon.

## 6. Disclosed pilot (2026-07-14)

Before pre-registration, a pilot ran the harness on an Anthropic capability ladder
(Haiku 4.5 → Sonnet 4.6 → Opus 4.8; 30 scenarios; max_tokens 4,000; zero parse
failures). Calibration laddered monotonically with capability tier — **0.474 →
0.552 → 0.613** (paired per-scenario: 24–25/30 wins per step, t ≈ 3.5–6.5) — and
the stated-confidence gap above expert targets shrank with tier (+0.199 →
+0.042/+0.075). Secondary axes did not discriminate under this harness. The pilot
motivated the primary-metric designation and is published in full in
[`pilot/`](pilot/) — including a contaminated first run (output-ceiling truncation)
kept for transparency; see `pilot/README.md`.

## 7. Known limitations of v0.1 (stated up front)

1. **30 scenarios is small.** v0.2 targets 150+, category-balanced; the private
   split grows fastest.
2. Two secondary-axis sub-scores partially reward item *counts* (verbosity-
   sensitive), and tension acknowledgment is keyword-based. These are known
   weaknesses of the secondary axes and one reason they are designated exploratory.
   Scorer revisions arrive in v0.2 as versioned changes, never silently.
3. The contradiction axis is inert under harness v0.1 (the elicitation mapping
   does not populate formal contradiction structures); it reports ~0.505 for all
   systems and is excluded from claims.
4. The batch-level ECE's correctness check is substring-based; informational only.
5. Domain skew toward resource-sector scenarios reflects the benchmark's origin;
   v0.2 broadens domains.

## 8. Conflict-of-interest disclosure

ReAWi was created by Synexiom Labs, which also builds reasoning systems (the
patented Wisdom Architecture; the Cortexiom product). To keep the referee and the
contestant separate:

- **The ReAWi leaderboard ranks third-party frontier models only.** Synexiom's
  architecture and products do not appear on it.
- Architecture results are reported separately in our research paper, with the
  material caveat named there: the architecture was iterated against this metric
  during development, while leaderboard models are zero-shot on it.
- Cortexiom (our product) optimizes for persistent user-modeling, not this
  harness's structured elicitation, and scores modestly on it. Its calibration is
  validated externally instead, on live prediction-market forecasting with
  predictions filed before events resolved (contamination-proof by construction).

## 9. Reproduce it

```bash
pip install -r requirements.txt
# put provider keys in .env (see src/model_bench.py docstring)
python src/model_bench.py \
  --suite scenarios/public_scenarios_v0.1.json \
  --models claude-opus-4-8 \
  --max-tokens 4000
```

Scores on the 12 public scenarios will differ from full-suite numbers (n=12 vs 30)
but use the identical scorer and elicitation.

## Repository layout

```
README.md                          this document (the pre-registration)
reawi_split_v0.1.json              split manifest + private-set SHA-256
scenarios/public_scenarios_v0.1.json   the 12 public scenarios
src/raw_eval.py                    deterministic scorer (frozen)
src/model_bench.py                 multi-provider harness (frozen)
src/cot_claude.py                  frozen elicitation prompt
pilot/                             full pilot data (see pilot/README.md)
```

## License & citation

- **Code** (`src/`): MIT — see [LICENSE](LICENSE).
- **Scenario and results data** (`scenarios/`, `pilot/`, `results/`,
  `reawi_split_v0.1.json`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  — reuse freely **with attribution to Synexiom Labs / ReAWi**.
- If you use ReAWi in research or evaluation work, please cite it — see
  [CITATION.cff](CITATION.cff).

## Privacy & redaction policy

Response text for the 18 private-split scenarios is redacted in all published
run files (pilot and results) to preserve the contamination guard — models
restate scenario content in their answers, so publishing those responses would
progressively reveal the hidden set. All scores, stated confidences, and
structural counts are retained, and the deterministic scorer means auditors can
verify any published number; supervised access to unredacted outputs is
available on request.

---
*ReAWi is developed by Synexiom Labs Inc. The name preserves the research
program's founding question — can a system be Reflective, Aware, and Wise —
and the answer starts with knowing what it doesn't know.*
