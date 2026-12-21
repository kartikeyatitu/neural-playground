# Neural Playground V1 — final stabilization report

Branch `fix/v1-final-stabilization`, created from `main` at `6a8a2af` (PR #9). 20 December 2026. Not yet committed.

## Findings (by severity)

| # | Severity | Finding | Status |
|---|---|---|---|
| B | High | `topPFilter` kept **no** token for 0 < p ≤ 10⁻⁹ and threw `fully-masked` on valid input. | Confirmed, fixed |
| C | High | Suppression was applied after softmax. If a suppressed token's logit was large enough to underflow every other probability to 0, generation threw. | Confirmed, fixed |
| A | Medium | With top-k, `chooseNextToken` replaced the `kept` flags with top-k's, so suppressed tokens were reported as kept when k ≥ the number of allowed tokens. Selection was unaffected (their probability was 0). | Confirmed (external review), fixed |
| E | Medium | `applyTemperature` silently returned ±∞ when z/T overflowed; the later error blamed the logits. | Confirmed, fixed |
| F | Low | Suppressed ids outside the vocabulary were silently ignored. | Confirmed, fixed |
| D | Low | A fully suppressed vocabulary threw a typed error with a misleading message. | Confirmed, fixed |
| G | — | With tied maximum logits, low-temperature softmax splits the mass (not one-hot). | Code correct; lesson wording fixed |
| H | Low | `decodeStep` accepted a KV cache whose layers held different numbers of positions (or keys without matching values) and decoded at the wrong position. Found in the final polish pass (`feature/v1-final-polish`). | Confirmed, fixed |
| W | Medium (teaching) | Several explanations overstated claims (greedy loops as evidence, greedy as correct, low T as deterministic, suppression as universal, KV-cache savings, estimates). | Fixed |

## Root causes

- **A:** `kept` held whichever stage ran last, instead of the intersection of every stage.
- **B:** the top-p loop tested "mass ≥ p − tolerance" *before* adding a token. With mass 0 and p below the tolerance, the test was already true.
- **C:** suppression zeroed probabilities and renormalised *after* a full softmax. Underflow had already destroyed the information it needed.
- **D, F:** there was no validation of the suppression list.
- **E:** `applyTemperature` validated T but not z/T.
- **H:** `decodeStep` read the position from layer 0 only and never checked the other layers.

## Design decisions

- Suppression is computed in logit space by `allowedProbabilities`, which is a softmax over the allowed logits only. It is mathematically equal to "softmax, then zero and renormalise", but exact under underflow.
- The `kept` flag means *eligible*: allowed AND inside every filter that ran. The flags of each stage are exposed separately in `TokenChoice.stages`.
- Filters never keep a zero-probability token. Top-p keeps first, then tests, so the crossing token is kept and at least one token survives for any p > 0.
- `suppressionMask` validates ids and refuses a fully suppressed vocabulary with `fully-masked`.
- `applyTemperature` refuses an overflowing z/T with `invalid-scale`.
- Greedy decoding stays a separate strategy; it never calls `applyTemperature`.

## Regression tests (`lib/inference/inference.test.ts`, "stabilization regressions")

A: kept flags with suppression and top-k; the flags are the AND of the stages, and only kept tokens carry probability · B: tiny p, `Number.MIN_VALUE`, and zero-probability tokens · C: underflowing suppressed logit, and equality with renormalisation · D: fully suppressed vocabulary, for greedy and sampling · E: overflowing temperature, plus extreme small and large T · F: unknown suppressed ids · suppressed tokens never drawn for any u · G: ties at low temperature. The top-p exercise also gained a tiny-p case.

## Verification

`npm run test` (1,797 tests in 91 files), `npm run typecheck`, `npm run lint`, `npm run build` (35 static pages, run in a copy of the working tree) and `git diff --check`: all exit 0. Browser checks on the production build: 26 routes × 3 widths with no overflow, console errors or preview banners; 26 internal links return 200; 40 Tab stops on the filters explorer, all `:focus-visible` with an outline; 0 of 200 motion-safe elements animate under reduced motion; 0 layout problems on the 21 LLM Inference pages at three widths.
