# MegaCompressor functional ACLNN entry

`aclnnFiMegaCompressorGetWorkspaceSize` and `aclnnFiMegaCompressor` submit QW,
Compressor, and Index K (including the long KV scatter) through one executor.
The three device kernels remain separate. The API returns `q`, `q_descale`,
and FP32 `weights`; the four caches are updated in place. Latent is internal.

Build and install the host library after sourcing the CANN toolkit environment:

```bash
cmake -S csrc/kernels/attention/mega_compressor -B /tmp/mega-compressor-build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mega-compressor-build
cmake --install /tmp/mega-compressor-build --prefix /tmp/mega-compressor-install
```

Link `libflashinfer_mega_compressor.so` and include
`flashinfer/aclnn_mega_compressor.h` from that install prefix. Put the matching
QW, Compressor, and Index K op packages on `ASCEND_CUSTOM_OPP_PATH` before
initializing CANN. This standalone build does not add a wheel dependency or
change the Python composite entry.

The entry targets A2/A3 and has been tested on A2. Nonempty inputs must select
Compressor's token-aligned TH inference path (`cmp_ratio=2`, `coff=1`,
`cache_mode=2`, `grad_enabled=false`). Standalone Compressor retains its BSH
interface. Each QLI cache may use its own block and slot strides with a
contiguous last axis. As with the constituent kernels, the caller must pass
valid device metadata and distinct, in-range slot addresses or `[-1,-1]`.
