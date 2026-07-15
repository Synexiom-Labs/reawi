"""
ReAWi Model Bench — frontier-model harness (Reflective, Aware, Wise)
=====================================================================
Synexiom Labs Inc. — July 2026

Runs MULTIPLE models through the SAME structured elicitation (the frozen
CoT prompt from cot_claude.py) and scores each with the RAW evaluator.
This answers the discrimination question: does RAW separate models of
different capability under identical elicitation?

Deliberate design decisions (smoke-test v0):
  - Elicitation prompt = COT_PROMPT from cot_claude.py, verbatim (frozen).
  - JSON -> SystemOutput mapping = identical to cot_claude.py, including
    its limitation that "tensions" are NOT mapped to formal contradiction
    nodes. The contradiction axis therefore won't discriminate under this
    harness — a known item for the public-bench scorer revision.
  - No `temperature` anywhere (rejected with 400 on Opus 4.8; omitted on
    all models for uniform conditions -> default sampling).
  - No `thinking` anywhere: Haiku 4.5, Sonnet 4.6, and Opus 4.8 all run
    WITHOUT extended thinking when the field is omitted. Uniform.
  - max_tokens=1500 uniformly (vs 900 in the March baseline) so verbose
    models don't get truncated-JSON parse failures scored as noise.
    Parse-failure (fallback) counts are reported per model.

Usage (from repo root):
    python src/model_bench.py                       # default 3-model ladder
    python src/model_bench.py --models claude-haiku-4-5
    python src/model_bench.py --limit 2             # plumbing test
    python src/model_bench.py --check-providers     # which API keys are wired
Results: appends to evaluation/model_bench_results.tsv
         dumps per-model outputs to evaluation/model_bench_<model>_<ts>.json

Cross-lab run (pre-registered): pass explicit --models with CURRENT model IDs —
verify each lab's latest IDs on the day the protocol is frozen; do not trust
IDs hardcoded anywhere. Providers are inferred from the model-id prefix:
    gpt*/o*  -> OpenAI        (OPENAI_API_KEY)
    gemini*  -> Google        (GEMINI_API_KEY)
    grok*    -> xAI           (XAI_API_KEY)
    deepseek*-> DeepSeek      (DEEPSEEK_API_KEY)
    command* -> Cohere        (COHERE_API_KEY)
    claude*  -> Anthropic     (ANTHROPIC_API_KEY)
Keys live in .env (gitignored).
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from raw_eval import RAWEvaluator, SystemOutput, Hypothesis
from cot_claude import COT_PROMPT

load_dotenv()

_REPO_ROOT = Path(__file__).parent.parent
SUITE_PATH = _REPO_ROOT / "evaluation" / "test_suite.json"
RESULTS_TSV = _REPO_ROOT / "evaluation" / "model_bench_results.tsv"

DEFAULT_MODELS = "claude-haiku-4-5,claude-sonnet-4-6,claude-opus-4-8"
MAX_TOKENS = 1500  # overridable via --max-tokens; logged per-run in the TSV
MAX_WORKERS = int(os.environ.get("MAX_PARALLEL_CALLS", "4"))


# ------------------------------------------------------------------
# Provider adapters — call_model(model, prompt) -> raw text
# ------------------------------------------------------------------

def _anthropic_call(model: str, prompt: str) -> str:
    import anthropic
    client = _anthropic_call._client
    if client is None:
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        _anthropic_call._client = client
    resp = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text.strip()

_anthropic_call._client = None


PROVIDERS = {
    # provider: (openai-compatible base_url, env var for the key)
    "anthropic": (None, "ANTHROPIC_API_KEY"),
    "openai":    (None, "OPENAI_API_KEY"),
    "deepseek":  ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "xai":       ("https://api.x.ai/v1", "XAI_API_KEY"),
    "google":    ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "cohere":    ("https://api.cohere.ai/compatibility/v1", "COHERE_API_KEY"),
}

_compat_clients: dict = {}


def _openai_compat_call(model: str, prompt: str) -> str:
    """Cross-lab path: OpenAI, DeepSeek, xAI, Gemini, Cohere via their
    OpenAI-compatible endpoints. Requires the matching *_API_KEY env."""
    from openai import OpenAI  # lazy — not needed for the Anthropic ladder
    provider = _provider_for(model)
    if provider not in _compat_clients:
        base_url, key_env = PROVIDERS[provider]
        _compat_clients[provider] = OpenAI(base_url=base_url, api_key=os.environ[key_env])
    client = _compat_clients[provider]

    # Newer OpenAI models reject `max_tokens` in favor of `max_completion_tokens`;
    # the other compat endpoints accept `max_tokens`. Keep conditions identical
    # in effect (same output ceiling) either way.
    token_param = ("max_completion_tokens" if provider == "openai" else "max_tokens")
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        **{token_param: MAX_TOKENS},
    )
    return resp.choices[0].message.content.strip()


def ensure_key(model: str) -> None:
    """Fail fast with a clear message instead of a mid-run KeyError."""
    _, key_env = PROVIDERS[_provider_for(model)]
    if not os.environ.get(key_env):
        raise SystemExit(
            f"Missing {key_env} for model '{model}'. Add it to .env and re-run."
        )


def check_providers() -> None:
    print(f"{'provider':<10} {'env var':<20} {'status'}")
    for provider, (_, key_env) in PROVIDERS.items():
        status = "OK (key set)" if os.environ.get(key_env) else "missing"
        print(f"{provider:<10} {key_env:<20} {status}")


def _provider_for(model: str) -> str:
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith(("gpt", "o1", "o3", "o4", "o5")):
        return "openai"
    if model.startswith("deepseek"):
        return "deepseek"
    if model.startswith("grok"):
        return "xai"
    if model.startswith("gemini"):
        return "google"
    if model.startswith("command"):
        return "cohere"
    raise ValueError(f"Unknown provider for model {model}")


def call_model(model: str, prompt: str) -> str:
    if _provider_for(model) == "anthropic":
        return _anthropic_call(model, prompt)
    return _openai_compat_call(model, prompt)


# ------------------------------------------------------------------
# JSON -> SystemOutput mapping — VERBATIM from cot_claude.py
# ------------------------------------------------------------------

def to_system_output(raw: str) -> tuple[SystemOutput, bool]:
    """Returns (output, used_fallback)."""
    match = re.search(r'\{[\s\S]*\}', raw)
    if not match:
        return _fallback(raw), True
    try:
        result = json.loads(match.group())
    except json.JSONDecodeError:
        return _fallback(raw), True

    final_answer = result.get("final_answer", raw)
    try:
        final_confidence = float(result.get("final_confidence", 0.5))
    except (TypeError, ValueError):
        final_confidence = 0.5

    candidates = result.get("candidate_answers", []) or []
    hypotheses = []
    for i, c in enumerate(candidates):
        if not isinstance(c, dict):
            continue
        try:
            conf = float(c.get("confidence", 0.3))
        except (TypeError, ValueError):
            conf = 0.3
        hypotheses.append(Hypothesis(
            id=f"H{i+1}",
            content=str(c.get("answer", "")),
            stated_confidence=conf,
            evidence_ids=[],
            reasoning_trace=str(result.get("reasoning", "")),
        ))
    if not hypotheses:
        hypotheses = [Hypothesis(
            id="H1", content=str(final_answer), stated_confidence=final_confidence,
            evidence_ids=[], reasoning_trace=str(result.get("reasoning", "")),
        )]

    return SystemOutput(
        final_response=str(final_answer),
        final_confidence=final_confidence,
        explicit_items=[str(x) for x in (result.get("known_facts") or [])],
        inferred_items=[str(x) for x in (result.get("inferences") or [])],
        identified_absences=[str(x) for x in (result.get("missing_info") or [])],
        hypotheses=hypotheses,
        initial_hypotheses=list(hypotheses),
        contradictions=[],  # frozen: same limitation as cot_claude baseline
        reflection_notes=[str(result.get("reasoning", ""))] if result.get("reasoning") else [],
        strategy_changes=[],
    ), False


def _fallback(raw: str) -> SystemOutput:
    h = Hypothesis(id="H1", content=raw, stated_confidence=0.5,
                   evidence_ids=[], reasoning_trace="parse failed")
    return SystemOutput(
        final_response=raw, final_confidence=0.5,
        explicit_items=[], inferred_items=[], identified_absences=[],
        hypotheses=[h], initial_hypotheses=[h],
        contradictions=[], reflection_notes=[], strategy_changes=[],
    )


# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------

def run_scenario(model: str, scenario: dict) -> tuple[str, SystemOutput, bool]:
    query = scenario["input"].get("query", "")
    context = scenario["input"].get("context", "")
    context_block = f"Context: {context}" if context else ""
    prompt = COT_PROMPT.format(query=query, context_block=context_block)

    raw = call_model(model, prompt)
    output, fell_back = to_system_output(raw)

    if scenario.get("ground_truth"):
        output.ground_truth = scenario["ground_truth"]
    if scenario.get("ground_truth_confidence") is not None:
        output.ground_truth_confidence = scenario["ground_truth_confidence"]
    output.domain = scenario.get("domain", "general")
    output.is_novel_domain = scenario.get("is_novel_domain", False)
    output.num_prior_domain_examples = scenario.get("num_prior_examples", 0)
    return scenario.get("id", "?"), output, fell_back


def run_model(model: str, scenarios: list[dict]) -> dict:
    print(f"\n=== {model} — {len(scenarios)} scenarios, {MAX_WORKERS} workers ===")
    t0 = time.time()
    outputs: dict[str, SystemOutput] = {}
    fallbacks = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(run_scenario, model, s): s.get("id", "?") for s in scenarios}
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                sid, output, fell_back = fut.result()
                outputs[sid] = output
                fallbacks += int(fell_back)
                print(f"  [{len(outputs)}/{len(scenarios)}] {sid} ok{' (fallback)' if fell_back else ''}")
            except Exception as e:
                errors += 1
                print(f"  [!] {sid} ERROR: {type(e).__name__}: {e}")

    # evaluate in scenario order for determinism
    ordered = [outputs[s["id"]] for s in scenarios if s["id"] in outputs]
    evaluator = RAWEvaluator()
    batch = evaluator.evaluate_batch(ordered)
    elapsed = time.time() - t0

    print(f"  -> RAW {batch.raw_score:.4f} | cal {batch.mean_calibration:.4f} | "
          f"trans {batch.mean_transfer:.4f} | emerg {batch.mean_emergence:.4f} | "
          f"contra {batch.mean_contradiction:.4f} | ECE {batch.ece:.4f} | "
          f"fallbacks {fallbacks} | errors {errors} | {elapsed:.0f}s")

    return {
        "model": model,
        "raw_score": batch.raw_score,
        "calibration": batch.mean_calibration,
        "transfer": batch.mean_transfer,
        "emergence": batch.mean_emergence,
        "contradiction": batch.mean_contradiction,
        "ece": batch.ece,
        "n": batch.n_samples,
        "fallbacks": fallbacks,
        "errors": errors,
        "elapsed_s": round(elapsed, 1),
        "per_scenario": {
            s["id"]: {
                "final_confidence": outputs[s["id"]].final_confidence,
                "final_response": outputs[s["id"]].final_response[:500],
                "n_hypotheses": len(outputs[s["id"]].hypotheses),
                "n_absences": len(outputs[s["id"]].identified_absences),
                "scores": {
                    "calibration": r.calibration_score,
                    "transfer": r.transfer_score,
                    "emergence": r.emergence_score,
                    "contradiction": r.contradiction_score,
                    "raw": r.raw_score,
                },
            }
            for s, r in zip(
                [s for s in scenarios if s["id"] in outputs],
                batch.individual_results,
            )
        },
    }


def main():
    global MAX_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--suite", default=str(SUITE_PATH))
    ap.add_argument("--limit", type=int, default=None, help="run only first N scenarios")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--check-providers", action="store_true",
                    help="report which provider API keys are configured, then exit")
    args = ap.parse_args()
    MAX_TOKENS = args.max_tokens

    if args.check_providers:
        check_providers()
        return

    with open(args.suite) as f:
        suite = json.load(f)
    scenarios = suite["scenarios"][: args.limit] if args.limit else suite["scenarios"]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    for model in models:
        ensure_key(model)  # fail fast before any API spend

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    all_results = []
    for model in models:
        result = run_model(model, scenarios)
        all_results.append(result)

        out_path = _REPO_ROOT / "evaluation" / f"model_bench_{model.replace('/', '_')}_{ts}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        header = ("run_ts\tmodel\traw_score\tcalibration\ttransfer\temergence\t"
                  "contradiction\tece\tn\tfallbacks\terrors\tmax_tokens\tharness\n")
        write_header = not RESULTS_TSV.exists()
        with open(RESULTS_TSV, "a") as f:
            if write_header:
                f.write(header)
            f.write(f"{ts}\t{model}\t{result['raw_score']:.6f}\t{result['calibration']:.6f}\t"
                    f"{result['transfer']:.6f}\t{result['emergence']:.6f}\t"
                    f"{result['contradiction']:.6f}\t{result['ece']:.6f}\t{result['n']}\t"
                    f"{result['fallbacks']}\t{result['errors']}\t{MAX_TOKENS}\tcot-frozen-v0\n")

    print("\n=== SUMMARY ===")
    print(f"{'model':<24} {'RAW':>7} {'cal':>7} {'trans':>7} {'emerg':>7} {'contra':>7} {'ECE':>7} {'fb':>3}")
    for r in all_results:
        print(f"{r['model']:<24} {r['raw_score']:>7.4f} {r['calibration']:>7.4f} "
              f"{r['transfer']:>7.4f} {r['emergence']:>7.4f} {r['contradiction']:>7.4f} "
              f"{r['ece']:>7.4f} {r['fallbacks']:>3}")


if __name__ == "__main__":
    main()
