# Model tuning playbook

How to take a new model from "it loads" to a tuned production configuration, one gated step at a time. Every step below follows the same shape: **principle** (why it matters), **procedure** (what to run), **gate** (the number that decides keep or drop), **failure mode** (what goes wrong), and **rollback** (how to undo it). The worked example throughout is the December 11, 2026 tuning of Swift-Qwen4-35B-A3B (a reasoning-distilled derivative of Qwen4-35B-A3B) on a 16 GB RX 9070 XT (gfx1201) with 32 GB RAM, but the sequence generalizes to any new model or quant.

The core discipline: **change one variable at a time, decide with a pre-registered numeric gate, and keep a named rollback for every promotion.** A tuning result you cannot roll back is not a result, it is a commitment.

## 0. Baseline first

### Pre-flight host hygiene

Before any measurement, put the host in a known-clean state; otherwise the first numbers measure the machine, not the model.

- **Antivirus exclusion:** add the models/packs directory to the OS antivirus exclusion list (an explicit, owner-approved security change) *before* the first load, so real-time scanning of a freshly written multi-GB pack cannot masquerade as a prefill stall.
- **Drain before stopping:** never stop or restart the engine with requests in flight; drain to idle/queued=0 first (see §12).
- **VRAM idle check:** after any engine exit, confirm the process is gone and wait ~5s for dedicated GPU memory to return to desktop idle before starting the next arm. Unreleased VRAM is a wedge warning, not a baseline.
- **Quiet GPU:** keep other GPU workloads (browser hardware acceleration, video, container GPU jobs) quiet during sweeps so the OS does not preempt long compute dispatches.

**Principle.** You cannot claim an improvement without a same-day, same-hardware baseline. Published numbers, other people's benchmarks, and last week's logs are context, not evidence.

**Procedure.** Before touching anything, record for the incumbent model: coding / tool-JSON / reasoning decode tok/s, long-context agent decode, cold prefill tok/s, reasoning-token counts, empty-response rate, and multi-round append wall time. Use identical prompts for every later comparison.

**Gate.** Baseline table exists and is reproducible within noise (~±3% on Windows HIP).

**Failure mode.** Comparing a warm incumbent against a cold candidate (or vice versa) — cache state alone swung coding decode from 107 to 192 tok/s in the worked example.

**Rollback.** N/A; this step only measures.

## 1. Model and quant selection

**Principle.** On a streaming MoE setup, VRAM is expert slots. Every extra gigabyte holds roughly 700 more GPU-resident experts, so a smaller quant is not just "less precise" — it is faster at long context because fewer experts stream over PCIe per step. Judge quants by quality-per-VRAM, not size alone.

**Procedure.**

1. Prefer an official quant from the model publisher when one exists. In the worked example, official GSQ-RCO GGUF tiers were available the same day as the BF16 release, making a DIY quant unnecessary.
2. Compare tiers on published KLD and same-top-p agreement, plus on-GPU footprint. Example: IQ3_S at 15.11 GB on GPU (KLD 0.116, same-top-p 86.2%) vs IQ3_XXS at 14.03 GB (KLD 0.148, same-top-p 84.7%). The XXS tier was chosen: ~1 GB returned to the expert cache outweighs the small KLD delta for agent workloads.
3. Check what actually differs from the base model. Swift differed from base Qwen4 in only 100 attention tensors; 811 expert/embedding/output tensors were byte-identical, and the PLE/n-gram table was identical — meaning shared shards could be reused (see §2).
4. Sanity-check the derivative's claims: eval context, effort level, and where it loses (e.g. low-effort GPQA). Distilled models can be "faster but sloppier"; the replay gate in §11 is the arbiter.

**Gate.** Chosen tier leaves enough VRAM headroom for KV + draft model + expert cache at target context (worked example: ~0.56 GiB free at 131K context is workable; less is fragile).

**Failure mode.** Picking the largest quant that fits, then starving the expert cache and losing more decode speed than the precision buys.

**Rollback.** Keep the previous model's files and config untouched until the new model passes §11. Deleting the old model is a separate, explicit decision.

## 2. Pack build

**Principle.** The serve layer loads a native pack, not raw GGUF. A new model usually needs its trunk split and repacked; shared tables (PLE) can be hardlinked instead of copied.

**Procedure.**

```text
python terminal/tools/qwen4_split_gguf.py <shard1.gguf>   # -> trunk40-<model>.gguf
python terminal/tools/iq_pack.py --gguf trunk40-<model>.gguf --out <model-dir>\pack --compat-bf16
```

- Hardlink any byte-identical shared shard (e.g. the PLE table) from the existing model directory: zero extra disk, source untouched.
- In the serve config, replace pack/native paths in **both** `args` and `args_written`. `args` is authoritative; editing only one silently re-injects the old pack at launch.

**Required build geometry (Qwen4/Swift packs).** The engine is compiled for one model geometry. Qwen4-35B-A3B and derivatives such as Swift require `-DSTRATA_GEOMETRY=q4_lite` at CMake configure time; the default geometry is `flash_next`. A fresh build without the flag dies loading the pack with `native experts: expert geometry is not whole blocks` (observed with gu=16, d=21, n_embd=2560, n_ff=640, Q8_K activation block 256). That symptom means wrong compiled geometry, not a corrupt pack: rebuild with `-DSTRATA_GEOMETRY=q4_lite` and verify `strata --geometry` prints `q4_lite` before debugging the pack or config.

**Gate.** Engine loads, `/health` reports the new model name and full context, smoke prompt returns non-empty.

**Auto-injection check.** Some serve layers re-inject a default/base pack at launch if the config still references it. Verify the *launched* pack path (startup log / effective args), not just the file you edited. The tell-tale mismatch is a load error naming an early tensor, e.g. `blk.0.attn_qkv.weight: pack holds tensor only in GGUF form` — that means the engine was handed the wrong (base) pack, not that the new pack is corrupt. Fix the config reference in both arg sets; do not rebuild the pack.

**Failure mode.** `pack holds tensor only in GGUF form` at load — the serve layer re-injected the base model's pack because the config edit missed `args`.

**Rollback.** Restore the previous config file (keep a `.pre-<model>.bak` copy) and relaunch.

## 3. Recommended sampling, aligned end to end

**Principle.** A distilled model ships with a sampling recipe; running it under the base model's settings (or an agent client's defaults) can erase its gains or cause loops/empties. The recipe must match at **every** layer: model card, serve config, and the agent client's request defaults.

**Procedure.** Worked example recipe: `reasoning_effort xhigh`, temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1.0. The agent client was still sending presence_penalty 1.5; flipping it to 0 (live via deployment env, then durably in code) was required before any A/B meant anything.

**Sampling lock.** Freeze the full recipe (effort, temperature, top_p, top_k, min_p, presence/repetition penalties) identically at model card, serve config, and client defaults, and record it with the baseline. No speed measurement counts until the lock is in place — a penalty or effort mismatch changes token counts and invalidates every tok/s comparison downstream.

**Gate (before any speed work).** Smoke set passes with **0 empty responses and 0 loops**: 7/7 API prompts correct, plus one real agent task completing without loops or malformed tool calls. Speed tuning starts only after this correctness smoke is green.

**Failure mode.** Tuning engine knobs while the client fights the model with a stale penalty — you end up optimizing around a bug.

**Rollback.** Env-var override first (instant), code change second (durable). Keep both paths documented.

## 4. Strict A/B protocol

**Principle.** Sampling at temperature 1.0 has large run-to-run variance in token counts; tok/s and wall time on identical prompts are the comparable metrics.

**Procedure.** Identical prompt set per arm: coding ×3, tool-JSON ×2, reasoning ×2, plus one long-context agent-shaped prompt. Same effort, same sampling, fresh restart per arm, drain requests before stopping (see §12). Record completion/reasoning tokens, wall time, tok/s, empties, correctness, and draft acceptance from the engine log.

**Gate.** Candidate wins or ties on the agent-primary shape (coding + long-context) and does not regress empties/correctness. For any promotion decision, use **≥3 paired runs** (same prompts, alternating arms where practical) and require **non-overlapping ranges: min(new) > max(old)** on the deciding metric. Overlapping ranges are a tie, and ties keep the incumbent — a higher mean inside overlapping noise is not a win.

**Failure mode.** Prefix-cache artifacts: an arm that inherits a cached prefix looks impossibly fast. Force cold prompts (unique text, verify `cached_tokens=0`) for prefill comparisons; label warm numbers as warm.

**Rollback.** A/B arms run from config copies; production config changes only after the gate passes.

## 5. Drafting: confidence sweep and MTP vs DFlash2

**Principle.** Speculative drafting trades verification width against expert-union size. Rejected draft tokens expand the set of experts verified per step, costing PCIe streaming. There is an interior optimum, and it is empirical.

**Procedure.** Sweep draft confidence (worked example: 0.40 / 0.50 / 0.55 / 0.60) and the alternative drafter (MTP head) on the §4 prompt set.

Worked example results (coding tok/s / acceptance): conf 0.40 → 182.8 / ~69%; **0.50 → 192.5 / ~73%**; 0.55 → 187.3 / ~74%; 0.60 → 185.6 / ~82% (best tool/reasoning, coding ~4% lower); MTP → 128.3 / ~54%.

**Gate.** Keep the incumbent unless a challenger beats it on coding decode beyond noise. MTP was rejected decisively: its extra ~800 MB VRAM costs ~500 expert slots, and on a streaming-bound card that hurts base step latency more than its acceptance recovers. Note the engine requires `--spec >= 2` for the native pack; stripping it breaks loading.

**Failure mode.** Chasing acceptance percentage instead of tok/s — conf 0.60 had the highest acceptance and lower coding decode.

**Rollback.** Draft settings are config-only; restore prior values and restart.

## 6. Cold prefill diagnosis

**Principle.** A 25–80× prefill collapse (43–60 tok/s vs a healthy 1,200+) is a stall, not a tuning problem. Diagnose before tuning.

**Procedure.**

1. Restart with `STRATA_PREFILL_TIMING=1`, run one cold ~5K unique prompt, read the phase split. Worked example healthy split: QSA attention 58.6%, wait-copy 13.9%, GEMM 6.3%.
2. Check shared GPU memory and disk I/O during the run for WDDM paging or page-fault thrash.
3. Verify the fast paths are actually on: hipBLASLt tuning table (`STRATA_HIPBLASLT_TABLE=on`, confirm in startup log), WMMA GEMM, fused IQ dequant.
4. Suspect first-load effects after a model swap: cold page cache plus OS antivirus scanning a freshly written multi-GB pack. Add the models directory to the antivirus exclusion list (an explicit, owner-approved security change) to prevent recurrence.

**Gate.** Cold prefill back in the healthy band for the hardware (~1.2K tok/s on the worked example) with no shared-memory paging.

**Failure mode.** A/B testing config knobs against a stall — every arm measures noise (all fixes landed 1,204–1,240 tok/s once warm).

**Rollback.** Diagnosis env vars are launch-time only; remove and relaunch.

## 7. Prefix reuse and tool-call correctness cherry-picks

**Principle.** Agent workloads replay growing histories every round. If the client drops `reasoning_content`, a naive server re-reads from token zero each round. Restoring the engine's own reply tokens server-side turns rounds into appends. Separately, parser bugs that swallow tool calls stall agents silently — correctness fixes outrank speed.

**Procedure.** Evaluate upstream serve-layer changes as a stack, lowest-risk first: tool-call parser fix, then prefix reuse, then its edit-guard companion. Acceptance tests (temperature 0):

- Append-only with reasoning dropped: cached ≥95% (worked example: 98.3%, 0.20s vs 2.04s cold).
- Mid-thread edit (e.g. PORT 8080→9191 at 60% depth): output uses the new fact, never the old; full invalidation (cached=0) is correct behavior for edits inside the resident prefix — reuse is all-or-nothing with recurrent state.
- Alternating threads: no cross-thread bleed.
- **Cached-token ceiling (hybrid recurrent + attention models):** on a mid-thread edit, `cached_tokens` must be **≤ the token offset of the edited message**. Overshoot means state from after the edit was reused — broken, regardless of whether the answer happens to look right.
- **Warm-vs-cold equivalence:** run the exact edited prompt warm (reuse path) and cold (`cached_tokens=0`, via nonce or fresh restart) at temperature 0. The first 64–128 tokens and the final answer must match, allowing only floating-point tie-breaks in reasoning text, never differing on edited facts or code. Any pre-edit fact in the warm run is stale state.
- Tool calls: single, prose+tool, parallel, hostile payload (literal closing tags inside argument strings), streaming parity.
- Unit suites for resident/slots/parser all green.

Deployment note: if the installed serve tree is older than the source branch, a wholesale file copy can break imports. Use a 3-way merge (installed ← base → candidate) per file, compile-check, and keep a dated backup of the installed files. Gate reuse behind an opt-in env flag (`STRATA_QWEN4_REUSE=1`) so rollback is removing one line.

**Gate.** All acceptance tests pass live on production serve; append wall time improves ~10×.

**Failure mode.** Stale-KV reuse after an edit — the model answering with pre-edit facts. The edit test exists precisely to catch this; never hand-hack deep conflicts in recurrent-state rollback code.

**Rollback.** Remove the env flag, or restore backed-up serve files and relaunch.

## 8. Prefill chunk A/B

**Principle.** Larger prefill chunks give denser matrix tiles but raise peak VRAM; on a 16 GB card the wrong chunk triggers WDDM paging, which is both slow and a wedge risk (§12).

**Procedure.** Fresh restart per arm, varied-text cold prompts at 5K and 18K (repeated-sentence prompts can be pathological for expert grouping), verify `cached_tokens=0` on every leg, watch dedicated and shared VRAM. Abort an arm if dedicated VRAM exceeds ~15.2 GB or shared memory spikes.

**Gate.** Promote only at ≥+5% cold prefill (worked example: 2048 → 4096 gave weighted 1,302.9 tok/s vs 1,215, promoted), with non-overlapping ranges across ≥3 paired runs (§4), and no decode drop. **Any shared-GPU-memory growth during the arm is a hard fail**, even if the speed gate passes: shared-memory paging is a wedge trigger and a long-context liability, not a trade-off.

**Failure mode.** Promoting on a warm or cached leg; or accepting +2% (inside noise) in exchange for VRAM headroom you will miss at 60K+ context.

**Rollback.** Config value restore + restart.

## 9. Engine micro-optimizations behind a hard gate

**Principle.** Small upstream engine changes (e.g. pruning speculative PLE prefetch to the active window width) can be real wins or noise. The gate decides, not the diff's elegance.

**Procedure.** Audit the diff first-hand before building. Cherry-pick onto a test branch, rebuild, bench paired runs against production on coding / tool / long-context, check startup VRAM delta and acceptance.

**Gate.** Promote only at ≥+5% long-context decode **or** ≥+4% coding decode across ≥3 paired runs with non-overlapping ranges (min(new) > max(old), §4), ≤2% regression elsewhere, zero VRAM spill. **Shared-GPU-memory growth is a hard fail** regardless of the speed delta. Drop below +3% (inside Windows HIP noise) or if acceptance falls under ~71%. Worked example: +6.67% long-context — promoted.

**Failure mode.** Swapping the production engine package on a single good run.

**Rollback.** Keep the previous engine package; swap back and relaunch. Name both packages explicitly.

## 10. Expert-profile recapture

**Principle.** The expert-residency profile was captured on the old model's routing. A distilled derivative reshapes routed blocks, so hot experts shift and VRAM may pin the wrong set. Recapture can lift long-context decode — or overfit.

**Procedure.** Capture only after the engine binary and parser are final (tracing retry loops pollutes the profile), at production sampling. Mix: ~60% multi-turn long-context coding/tool loops, 25% short/medium coding, 15% out-of-distribution work. **Volume floor: ≥100K generated tokens** across the capture (8–12 sessions is a session-count guide, not a substitute for token volume), spanning multiple repos/languages/task shapes — diversity is the point: a profile captured from one repo or a few thousand tokens encodes that workload, not the model's routing. Below the floor, do not build a candidate; keep capturing or keep the incumbent profile. Build with the reorder step (`make_profile.py --reorder`); omitting it is a silent no-op. Note: serve mode may not support routing dump directly — check whether capture is one-shot-generate-only or adaptive-save in serve, and say which you used.

**Gate.** Promote only at ≥+3% long-context decode, coding within −2%, and no slowdown on unseen out-of-distribution tasks. **Worked example: gate FAILED — candidate not promoted, production stayed on the previous profile, verified healthy.** A failed gate is a successful outcome: it is the system refusing a regression.

**Failure mode.** Capturing at wrong effort/penalty, overfitting to one repo, or promoting on the capture workload itself.

**Rollback.** Profile is a data swap: keep the old profile file, restore the config line.

## 11. Replay gate

**Principle.** Synthetic prompts do not catch agent-shaped failures. The final arbiter is real tasks through the real client.

**Procedure.** Six tasks: one long-context multi-round debug/fix, one parallel multi-tool turn, one hostile-payload file write (escaped quotes, backticks, literal closing tags in content), one test-driven self-correction, two unseen out-of-distribution tasks excluded from any profile capture.

**Permanent hostile regression fixture.** The hostile-payload case is not a one-off test; keep it as a permanent fixture in the parser test suite. Spec: a file-write tool call whose content argument contains, verbatim, escaped quotes, triple backticks, and literal closing sequences (`</think>`, `</tool_call>`, `</invoke>`, parameter closers), in both streaming and non-streaming modes and alongside a parallel multi-call turn. Assert the parsed argument equals the intended content byte-for-byte, all parallel calls are present, and no raw markup leaks into visible content. Any parser change must pass this fixture before it ships.

**Gate.** Hard bar: 0 swallowed tool calls, 0 empty responses, 0 loops, pass rate at or above baseline. **Wall-clock is the tie-breaker:** if pass rates tie, the candidate must also finish the replay set in total wall-clock at or below baseline to promote; a correctness tie with slower wall-clock keeps the incumbent.

**Failure mode (found in the worked example).** Hostile write truncated at a literal closing tag inside file content — the same "closing sequence inside a value ends the call" assumption in three parser places, with no lookahead. Fix all instances, add tests, rerun the failing tasks. Also watch for alternate tool-call spellings (e.g. `<function=invoke>`) being rejected before the declared name is read.

**Rollback.** Parser fixes are serve-layer; restore backed-up files if a fix regresses.

## 12. GPU wedge prevention

**Principle.** On Windows/WDDM + HIP, hard-killing the engine mid-kernel or mid-copy orphans compute contexts and can wedge the GPU until reboot (`hipErrorLaunchFailure`, deterministic hang on relaunch).

**Procedure.**

- Drain requests before stopping; never hard-kill mid-request.
- Confirm process exit and wait ~5s for dedicated GPU memory to return to idle between bench arms.
- Abort arms on VRAM guards (§8). Keep other GPU workloads quiet during sweeps.
- Early wedge signals: unreleased VRAM after exit, or clean prefill collapsing from ~1,200 to under 200 tok/s. Stop benchmarking; driver reset (Win+Ctrl+Shift+B) or reboot. Do not pollute A/B data with wedged runs.

**Gate.** No wedge across the full tuning sequence; any wedge invalidates that arm's numbers.

**Failure mode.** Treating wedge symptoms as model/config regressions and "fixing" the wrong layer.

**Rollback.** Reboot, relaunch serve from the production config, smoke-test before resuming.

## 13. Production cutover manifest

**Principle.** A promotion you cannot describe exactly cannot be rolled back exactly. Every production cutover records a six-line manifest, kept with the config backups:

```text
source-sha:    <engine/serve source commit>
engine:        <engine package/build identifier>
model-hashes:  <pack/shard hashes or sizes+names>
profile:       <expert profile file + capture date/volume>
env:           <launch env flags, e.g. reuse/opt-in flags>
flags:         <effective launch flags: spec, draft-conf, prefill, ctx, sampling lock>
```

**Gate.** Manifest written before the cutover is called done; rollback is restoring the previous manifest's six lines, not reconstructing them from memory.

**Failure mode.** "It was faster yesterday" with no record of which engine, profile, or flags produced the number.

## 14. Final numbers

> **Measured on:** RX 9070 XT 16 GB (gfx1201), 32 GB RAM, Windows; base Qwen4-35B-A3B UD-IQ3_XXS vs Swift-Qwen4-35B-A3B GSQ-RCO IQ3_XXS; identical prompts, xhigh, presence_penalty 0.

| Metric | Base model | Tuned Swift | Change |
| --- | ---: | ---: | ---: |
| Coding decode | ~186 tok/s | 192.5 | +3.5% |
| Tool-JSON decode | ~119 | 152–176 | +28–48% |
| Reasoning decode | ~87 | 227–238 | ~2.7× |
| Agent long-context decode | 31–37 | 34.6 → ~36.9 after §9 | top of range, then +6.67% |
| Cold prefill | ~600 tok/s | 1,302.9 | ~2.2× |
| Multi-round append | 2.04s re-read | 0.20–0.30s, ~98% cached | ~7–10× |
| Coding reasoning tokens | 286 mean | 197 | −31% |
| Empty responses | occasional | 0 across all tests | fixed |
| Tool-call swallow | present | fixed, parallel parses | fixed |

Decode alone undersells it: the production win is wall-clock per agent task — a third less reasoning, ~98% history reuse, double the prefill rate, and no retry tail from swallowed calls. Estimated 6-round task at ~40K context: ~5–6 minutes before, ~1.5–2.5 minutes after, warm follow-ups faster still.

## Checklist for the next model

1. Pre-flight host hygiene done; baseline table recorded (§0).
2. Quant tier chosen by KLD + VRAM math; old model retained (§1).
3. Pack built, both config arg sets updated, PLE/shared shards hardlinked; Qwen4/Swift engine built with `-DSTRATA_GEOMETRY=q4_lite` and `strata --geometry` verified (§2).
4. Sampling lock aligned at model, serve, and client layers; 0-empty/0-loop smoke green before speed work (§3).
5. Strict A/B passed (§4); drafting swept, drafter choice justified by VRAM (§5).
6. Cold prefill healthy; exclusions in place (§6).
7. Prefix reuse + parser acceptance tests green live, incl. cached≤edit-offset and warm-vs-cold equivalence (§7).
8. Prefill chunk gated at +5% (§8); engine picks gated at +5%/+4% (§9).
9. Profile recapture attempted at ≥100K generated tokens with workload diversity; promoted only at +3% with OOD check (§10).
10. Replay gate: 0 swallowed / 0 empty / 0 loops, wall-clock tie-breaker, hostile fixture permanent (§11).
11. Wedge discipline throughout (§12); six-line cutover manifest recorded (§13); final table published with hardware label (§14).
