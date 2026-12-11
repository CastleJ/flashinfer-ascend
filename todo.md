# Task: Port Compressor A2/A3 compact output with fused weighted RMSNorm

## Goal
Port Compressor into flashinfer-ascend with compact token output, 16-AIC A2 optimization, and fused per-128-column weighted RMSNorm, while preserving A2/A3 support.

## Checklist
- [x] Review recent arch22 operator PR patterns and identify minimal Compressor source closure.
- [x] Implement public contract, AOT declarations, arch22 kernel/host tiling, golden and tests.
- [x] Generate/freeze declarations as required and run focused static/unit validation.
- [x] Run available A2 NPU validation and report environment limitations.
- [x] Validate ape=None, ring state_block_table, state_cache mutation, and alias ABI on A2.
- [x] Reproduce device object identity and baseline performance with msprof.
- [x] Rebuild the latest A2 package after contract fixes.
- [x] Commit shared ACLNN adaptation and Compressor migration separately.
- [x] Run the 1000-case ATK regression against the latest FlashInfer package.
- [x] Analyze and classify regression failures.
- [x] Record final validation evidence and prepare the PR summary.
- [x] Build the final A3 package, push the branch, and create draft PR #59.
- [x] Replace the final LayerNorm experiment with weighted RMSNorm and validate the A2 package.
- [x] Run the 1000-case RMSNorm ATK regression and classify the remaining failures.
- [x] Profile compact-only versus fused RMSNorm and record equivalent-chain comparisons.

## Validation status
- A2/A3 AOT declarations frozen from the latest source.
- A2 final package built successfully after the optional/alias and output-shape fixes.
- Final focused tests: 7 passed; `git diff --check` passed.
- A2 clean-process smoke: passed.
- A2 invalid rows zeroed; state_cache mutated; new tiling marker observed.
- Device object SHA256 matches the original Issue package.
- Compact output only: P50/P95 33.9005/35.401 us.
- Fused weighted RMSNorm single operator at Issue shape, three-run pooled: P50/P95 35.41/36.24 us.
- Compact output + standalone NPU RMSNorm at Issue shape, three-run pooled: P50/P95 39.75/41.25 us.
- Six-case functional-equivalent msprof: fused is 1.66x-2.78x faster than the original chain; the target I01 fusion gain is 4.34 us over 360 pooled samples. D04 fusion delta is inconclusive.
- Issue original full chain: 152.20 us in one device trace; P95 unavailable.
- ATK: 1000 executed, 0 execution failures, 993 accuracy pass, 7 known state accumulation tolerance failures (`11, 175, 185, 393, 709, 746, 777`).
- A2 final package SHA256: `dc70c869e15702f326a9124b1b2d2c6e7e91b6889e306219bc6fa5de39beab78`.
- A3 `Ascend910C` package built successfully; SHA256 `707f80e2f6c720777a9acc629669cb76c973c8f43a9b9cb1839120a7887ed17c`. A3 device validation remains unavailable.
- Draft PR: https://github.com/xuanyuandy/flashinfer-ascend/pull/59.
- Final evidence: `D:\Code\SYNC_FILE\Compressor\FlashInfer_FusedRMSNorm_20261210`.
- Corrected three-version report: `final_evidence\三版本性能对比.md`.

## Progress
11/11
