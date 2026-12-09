# Task: Port Compressor A2/A3 C2 ring adaptation

## Goal
Port the Compressor output adaptation and 16-AIC optimization into flashinfer-ascend using its authoring and AOT conventions.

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

## Validation status
- A2/A3 AOT declarations frozen from the latest source.
- A2 final package built successfully after the optional/alias and output-shape fixes.
- Focused tests: 28 passed.
- A2 clean-process smoke: passed.
- A2 invalid rows zeroed; state_cache mutated; new tiling marker observed.
- Device object SHA256 matches the original Issue package.
- msprof P50/P95: 31.31/32.361 us; Block Num: 16.
- ATK: 1000 executed, 1000 successful, 991 accuracy pass, 9 same known FP32 state tolerance failures.
- A3 `Ascend910C` package built successfully (1 built, 0 failed); SHA256 `e6c99abd15eefc8c77e33f8e3f2f441a64c9bdba3a75cb8484205e39239bfc88`.
- A3 device validation remains unavailable because no A3 host is present.
- Draft PR: https://github.com/xuanyuandy/flashinfer-ascend/pull/59.
- ATK evidence: D:\Code\SYNC_FILE\Compressor\FlashInfer_ATK_1000_20261209.

## Progress
11/11
