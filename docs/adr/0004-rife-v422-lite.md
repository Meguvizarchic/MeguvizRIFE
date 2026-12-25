# ADR-0004: RIFE v4.22-lite Multi-Model Support, Graph Optimization, and Mixed-Precision Profile

## Status

Accepted (implementation verified on Linux host CPU, offline `mgst` SPIR-V verification, and Android ARM64 NDK Vulkan cross-compilation; on-device ARM GPU runtime/quality/performance qualification remains `PENDING_FINAL_DEVICE_ORACLE`).

## Context

`MeguvizRIFE` previously accepted only the single `rife-v4.6` manifest (`327`/`332` flow/mask blobs) and performed only text-only tail pruning and `BinaryOp(Add)+ReLU` fusion. Newer RIFE checkpoints—specifically `rife-v4.22-lite` (28,965-byte `flownet.param`, 9,759,728-byte `flownet.bin`)—achieve a strictly better speed–quality Pareto frontier, especially at `flow_scale = 8`, but introduce structural differences that `rife-v4.6` did not exercise:

1. Distinct internal blob names (`572` for 4-channel optical flow, `585` for 1-channel sigmoid mask; same channel ordering and polarity as `rife-v4.6` `327`/`332`, `padding = 32`, `inputs = ["in0", "in1", "in2"]`, `output = "out0"`).
2. A `MemoryData` layer type (32 `block*.convblock.*.beta` 1x1xC channel-scale tensors) not present in `rife46.ncnn-layers.json`.
3. Six 4-channel `rife.Warp` layers inside the feature pyramid (`warp_pack4.comp`), exposing a latent bug in the legacy `warp_pack4.comp` shader where `flow` and `image` shared a single `cstep` push constant even when their plane strides differed.
4. Significant graph-level optimization opportunities that require synchronized param + weight stream rewriting:
   - 32 `Convolution -> BinaryOp(Mul, MemoryData beta)` residual scaling blocks.
   - 3 unit-scale `Interp` layers, 4 full-channel `[0, 3)` `Crop` layers on RGB inputs, and a 4-layer redundant timestep spatial broadcast (`Crop -> Mul(0) -> Add(1) -> Mul(in2)`).
   - 32 dead output channels (`52 -> 20`) in the final `ConvTranspose_386 -> PixelShuffle(mode=0, factor=2)` head when only flow (`0..4`) and mask (`4..5`) are extracted.
5. `FP16` arithmetic overflow/precision risks on small residual `beta` values (`~3.65e-5`), motivating an explicit `MGR_PRECISION_VULKAN_FP16_STORAGE_FP32_MATH` profile (`fp16_storage=1, fp16_packed=1, fp16_arithmetic=0`).

## Decisions

### 1. Explicit Multi-Model Catalog (ADR-0001 Compliant)
- Add `models/catalog/rife422lite.manifest.json` and `models/catalog/rife422lite.ncnn-layers.json` (19 layers: strict superset of the 18-layer `rife46.ncnn-layers.json` adding `memorydata`, with 9 unused layers pruned in Phase 2).
- Never bundle model weights (`flownet.param`, `flownet.bin`) in any repository, SDK, or APK.
- `rife-v4.6` remains registered under its exact original manifest, blob names (`327`/`332`), and frozen CPU reference `effective_options_hash`.
- Non-`rife-v4.6` models (and non-zero `optimization_flags`) include model and optimization identity in `effective_options_hash` so distinct models or graph rewrites never collide.
- `mgr_plan_execution_info` reports `"model_id"` alongside sanitized `graphs` options without changing `MgrPlanDesc` / `MgrOutputSpec` ABI layouts.

### 2. Unified Param + Weight IR Optimizer (`graph_opt`)
- Add opt-in flags (default OFF):
  - `MGR_OPT_FOLD_CONV_BETA = 8` — folds `1x1xC` `MemoryData` scales into preceding activationless `Convolution` weights and biases, emitting FP32 (`0x00000000`) folded weights to avoid FP16 re-quantization drift (verified max float diff `<= 6.93e-5` vs `8.49e-3` when re-quantized to FP16).
  - `MGR_OPT_PRUNE_IDENTITY_OPS = 16` — eliminates unit-scale `Interp`, full-channel `[0, 3)` RGB `Crop`, and redundant `in2` spatial broadcast chains, followed by `ensureLightModeSplits` to guarantee `ncnn::Extractor::set_light_mode(true)` safety.
- Extend `MGR_OPT_PRUNE_UNUSED_TAIL = 1` with structural dead-channel trimming on `Deconvolution -> PixelShuffle(mode=0)` heads when all transitive consumers are validated axis-0 channel crops and the trimmed channel count preserves pack4 alignment (`new_num_output % 4 == 0`).
- When weights are rewritten, `Engine::runtimeGraph()` commits to both the rewritten `.param` text and the SHA-256 of the rewritten weight buffer so `runtime_graph_hash` captures weight mutations.
- All graph/weight parsing failures fail closed without loading partial networks.

### 3. `rife.Warp` Pack4 Stride Fix & Oracle Isolation
- Extend `src/backends/ncnn/legacy/upstream/warp.comp`, `warp_pack4.comp`, and `rife_warp.cpp` with explicit `flow_cstep` and `image_cstep` push constants (6 constants total) and FP32 coordinate clamping prior to `floor()`, matching CPU `Warp`.
- Keep frozen 4-constant oracle shaders in `tests/oracle/upstream/` and build `mgr-legacy-oracle` against `generated_oracle/` headers so `tests/oracle/source-lock.json` remains untouched.

### 4. Mixed-Precision Vulkan Profile & GPU Submission Optimization
- Add `MGR_PRECISION_VULKAN_FP16_STORAGE_FP32_MATH = 5` (`use_fp16_storage=1, use_fp16_packed=1, use_fp16_arithmetic=0`), advertised by `mgr_query_capabilities` on Vulkan domains.
- Deduplicate identical left/right inputs (`left == right` or `leftId >= 0 && leftId == rightId`) in `frame_gpu.inc` and `frame_rgb_owned.inc`, emitting `CacheObservation::SharedPending` without double cache publication or redundant AHB views.
- When `motionGuard` is disabled (or `!fusedWarp`), skip `gpuStatistics` / CPU `sampleMeans` and merge Stage 0 (preprocess) + Stage 2 (inference + fused/postproc) into a single `with_ncnn_gpu_owned` submission while preserving the host non-finite gate before writing the output lease (ADR-0002).

### 5. Android Composition Truthfulness
- Support `MGM_ANDROID_NCNN_LAYER_PROFILE=rife422lite` / `rife422lite-arm64` in `MeguvizMedia` Android composition builds.
- Builds compiled with the minimal `rife46` layer profile (which omits `memorydata`) truthfully report only `["rife-v4.6"]` via `frameSupportedModels()` and reject `rife-v4.22-lite` loads with `UNSUPPORTED` instead of failing deep inside `ncnn`.

## Qualification Scope

- Linux host CPU real-model verification, `mgst` offline SPIR-V `ncnn-compat` verification, and Android ARM64 NDK Vulkan cross-compilation confirm functional correctness, numerical fidelity, and binary link integrity.
- On-device Android ARM GPU execution, numerical parity against CPU FP32 reference, and real-time latency/thermal measurements remain separate `PENDING_FINAL_DEVICE_ORACLE` qualification gates (`workload_qualified = MGR_QUALIFICATION_UNVERIFIED`, `device_qualified = false`).
