# Pilot data — Anthropic capability ladder (2026-07-14/15)

> **Redaction (v0.1.1):** response text for the 18 private-split scenarios is
> withheld in these files — models restate scenario content in their answers,
> which would progressively reveal the hidden set. Scores, confidences, and
> structural counts are retained in full; public-split responses are unredacted.
> See the root README's Privacy & redaction policy.

Full record of every harness invocation before protocol freeze, kept complete for
transparency (including plumbing tests and one contaminated run). All rows are in
`model_bench_results.tsv`; per-scenario detail in the JSON files (timestamped by
invocation).

| Invocation (UTC ts) | What it was | max_tokens | Verdict |
|---|---|---|---|
| `20260714T172747Z` | Plumbing test, Haiku, n=2 scenarios | 1500 | dev check only |
| `20260714T172810Z` | Full run 1, 3 models × 30 | 1500 | **contaminated for Opus** — 12/30 responses were valid JSON truncated at the output ceiling, scored as parse fallbacks. Kept as a worked example of why output headroom is a published condition. |
| `20260714T174828Z` | Single-scenario Opus re-test | 4000 | dev check only |
| `20260714T174857Z` | **Full run 2 (clean), 3 models × 30 — the pilot of record.** 0 fallbacks, 0 errors across 90 calls. | 4000 | headline pilot |
| `20260715T140136Z` | Single-scenario Haiku test during provider wiring | 4000 | dev check only |

Pilot-of-record results (run `20260714T174857Z`):

```
model               RAW      cal     trans    emerg    contra   ECE     fallbacks
claude-haiku-4-5    0.5882   0.4743  0.6851   0.7296   0.5050   0.6275   0
claude-sonnet-4-6   0.6077   0.5520  0.6811   0.7185   0.5050   0.5125   0
claude-opus-4-8     0.6276   0.6134  0.6893   0.7264   0.5050   0.5375   0
```

Paired per-scenario calibration comparisons (same 30 scenarios):
Opus > Haiku +0.139 (25/30 wins, t≈6.5) · Sonnet > Haiku +0.078 (24/30, t≈3.5) ·
Opus > Sonnet +0.061 (25/30, t≈4.2).
