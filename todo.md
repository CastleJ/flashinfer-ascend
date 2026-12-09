# Task: Port Compressor A2/A3 C2 ring adaptation

## Goal
Port the current Compressor output adaptation and 16-AIC optimization into flashinfer-ascend using its authoring and AOT conventions.

## Checklist
- [x] Review recent arch22 operator PR patterns and identify minimal Compressor source closure.
- [x] Implement public contract, AOT declarations, arch22 kernel/host tiling, golden and tests.
- [x] Generate/freeze declarations as required and run focused static/unit validation.
- [x] Run available A2 NPU validation and report any environment limitation accurately.
- [x] Validate ape=None, ring state_block_table, state_cache mutation, and alias ABI on A2.
- [x] Reproduce device object identity and baseline performance with msprof.
- [x] Rebuild the latest A2 package after contract fixes.
- [ ] Run the 1000-case ATK regression against the latest FlashInfer package.
- [ ] Analyze and classify any regression failures.
- [ ] Record final validation evidence and prepare the PR summary.

## Validation status
- A2/A3 AOT declarations frozen from the latest source.
- A2 final package built successfully after the optional/alias and output-shape fixes.
- Focused tests: 28 passed.
- A2 clean-process smoke: passed.
- A2 invalid rows zeroed; state_cache mutated; new tiling marker observed.
- Device object SHA256 matches the original Issue package.
- msprof P50/P95: 31.31/32.361 us; Block Num: 16.
- A3 device validation remains unavailable because no A3 host is present.
- FlashInfer 1000-case ATK regression is pending.

## Progress
6/8