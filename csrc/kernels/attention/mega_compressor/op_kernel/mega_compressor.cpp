/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */


#include "mega_qw.h"
#include "mega_key.h"
#include "mega_tiling.h"
// Single specialization; the standalone Compressor template key is not used.
#define COMPRESSOR_TEMPLATE_TILING_KEY_H
#include "../../compressor/op_kernel/arch22/compressor_kernel_perf.h"

extern "C" __global__ __aicore__ void fi_mega_compressor(
    GM_ADDR x,
    GM_ADDR qr,
    GM_ADDR wq_b_nz,
    GM_ADDR wq_b_scale,
    GM_ADDR w_w,
    GM_ADDR rope_sin,
    GM_ADDR rope_cos,
    GM_ADDR wkv,
    GM_ADDR wgate,
    GM_ADDR state_cache,
    GM_ADDR norm_weight,
    GM_ADDR w_k,
    GM_ADDR norm_weight_k,
    GM_ADDR cache_index,
    GM_ADDR index_kv_cache,
    GM_ADDR index_kv_descale_cache,
    GM_ADDR long_kv_cache,
    GM_ADDR state_block_table,
    GM_ADDR cu_seqlens,
    GM_ADDR seqused,
    GM_ADDR start_pos,
    GM_ADDR ape,
    GM_ADDR q,
    GM_ADDR q_descale,
    GM_ADDR weights,
    GM_ADDR state_cache_out,
    GM_ADDR index_kv_cache_out,
    GM_ADDR index_kv_descale_cache_out,
    GM_ADDR long_kv_cache_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(optiling::MegaTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(optiling::MegaTiling, plan, tiling);
    GM_ADDR user = GetUserWorkspace(workspace);
    GM_ADDR latent = user + plan.latent;
    static_assert(sizeof(QuantGroupMatmulCustomTilingData) <= sizeof(plan.qw));
    static_assert(sizeof(optiling::IndexerPrologueKFullFusionTilingData) <= sizeof(plan.key));
    RunQW<MT_Prequant>(qr, user + plan.activation, wq_b_nz, wq_b_nz, wq_b_scale, user + plan.scales,
                        user + plan.projection, x, w_w, user + plan.wProjection, rope_sin, rope_cos,
                        q, q_descale, weights, user, reinterpret_cast<QuantGroupMatmulCustomTilingData*>(plan.qw));
    SyncAll<false>();
    {
        using namespace Compressor;
        using Model = COMPType<X_LAYOUT::TH, X_DTYPE::BF16, COFF::DISABLE, CACHE_MODE::RING_BUFFER,
                               GRAD_ENABLED::DISABLE>;
        TPipe pipe;
        CompressorKernelPerf<Model> pool(&pipe, &plan.cmp);
        pool.Init(x, wkv, wgate, state_cache, norm_weight, ape, state_block_table, cu_seqlens,
                  seqused, start_pos, latent, nullptr, nullptr, user);
        pool.Process();
    }
    SyncAll<false>();
    KernelIndexerPrologueKFullFusion key;
    key.Init(latent, w_k, norm_weight_k, rope_sin, rope_cos, cache_index, index_kv_cache_out,
             index_kv_descale_cache_out, long_kv_cache_out, user,
             *reinterpret_cast<optiling::IndexerPrologueKFullFusionTilingData*>(plan.key));
    key.Process();
}
