#include "aclnn_mega_compressor.h"

#include <cmath>
#include <initializer_list>
#include <limits>

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"

namespace {
OP_TYPE_REGISTER(FiIndexerPrologueQWPrequantized);
OP_TYPE_REGISTER(Compressor);
OP_TYPE_REGISTER(FiIndexerPrologueK);

constexpr uint64_t kWorkspaceAlignment = 512;

// QW's current kernel ABI declares four writable scratch tensors as inputs.
// The executor allocator only assigns offsets to allocations with a producer.
bool AssignScratch(const aclTensor* tensor, uint64_t elementBytes, uint64_t& end)
{
    const uint64_t bytes = static_cast<uint64_t>(tensor->Numel()) * elementBytes;
    if (end > std::numeric_limits<uint64_t>::max() - bytes - 2 * kWorkspaceAlignment) {
        return false;
    }
    end = (end + kWorkspaceAlignment - 1) & ~(kWorkspaceAlignment - 1);
    tensor->SetWorkspaceOffset(end);
    end += bytes + kWorkspaceAlignment;
    return true;
}

bool HasDenseStrides(const aclTensor* tensor, size_t firstAxis = 0)
{
    if (tensor == nullptr) {
        return true;
    }
    const auto& shape = tensor->GetViewShape();
    const auto& strides = tensor->GetViewStrides();
    if (tensor->GetStorageFormat() != op::Format::FORMAT_ND ||
        shape.GetDimNum() != strides.size() || firstAxis > shape.GetDimNum()) {
        return false;
    }
    int64_t expected = 1;
    for (size_t axis = shape.GetDimNum(); axis > firstAxis;) {
        --axis;
        const auto dim = shape.GetDim(axis);
        if (dim < 0 || (dim != 1 && strides[axis] != expected) ||
            (dim != 0 && expected > std::numeric_limits<int64_t>::max() / dim)) {
            return false;
        }
        expected *= dim;
    }
    return firstAxis == 0 || strides[0] >= expected;
}

bool IsNzWeight(const aclTensor* tensor, int64_t rows, int64_t cols)
{
    if (tensor->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ ||
        tensor->GetDataType() != op::DataType::DT_INT8 || tensor->GetViewOffset() != 0 ||
        rows <= 0 || cols <= 0) {
        return false;
    }
    const auto& storage = tensor->GetStorageShape();
    return storage.GetDimNum() == 4 && storage.GetDim(0) == (cols - 1) / 32 + 1 &&
           storage.GetDim(1) == (rows - 1) / 16 + 1 &&
           storage.GetDim(2) == 16 && storage.GetDim(3) == 32;
}

bool HasShape(const aclTensor* tensor, std::initializer_list<int64_t> dims)
{
    const auto& shape = tensor->GetViewShape();
    if (shape.GetDimNum() != dims.size()) {
        return false;
    }
    size_t axis = 0;
    for (auto dim : dims) {
        if (shape.GetDim(axis++) != dim) {
            return false;
        }
    }
    return true;
}
} // namespace

extern "C" aclnnStatus aclnnFiMegaCompressorGetWorkspaceSize(
    const aclTensor* x, const aclTensor* qr, const aclTensor* wqBNz, const aclTensor* wqBScale,
    const aclTensor* wW, const aclTensor* sin, const aclTensor* cos, const aclTensor* wkv,
    const aclTensor* wgate, aclTensor* state, const aclTensor* gamma, const aclTensor* wK,
    const aclTensor* gammaK, const aclTensor* cacheIndex, aclTensor* key, aclTensor* scale,
    aclTensor* longKv, const aclTensor* blockTable, const aclTensor* cuSeqlens,
    const aclTensor* seqused, const aclTensor* startPos, const aclTensor* ape,
    int64_t cmpRatio, int64_t coff, int64_t cacheMode, bool gradEnabled, double softmaxScale,
    double normEps, const aclTensor* q, const aclTensor* qDescale, const aclTensor* weights,
    uint64_t* workspaceSize, aclOpExecutor** outExecutor)
{
    if (workspaceSize == nullptr || outExecutor == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    *workspaceSize = 0;
    *outExecutor = nullptr;
    // Initialize opdev device state before the first tiling parse, even when
    // this is the first ACLNN call in the process. Keep executor caching off.
    InitL2Phase1Context("aclnnFiMegaCompressor", outExecutor);
    for (const auto* tensor : {x, qr, wqBNz, wqBScale, wW, sin, cos, wkv, wgate,
            static_cast<const aclTensor*>(state), gamma, wK, gammaK, cacheIndex,
            static_cast<const aclTensor*>(key), static_cast<const aclTensor*>(scale),
            static_cast<const aclTensor*>(longKv), blockTable, q, qDescale, weights}) {
        if (tensor == nullptr) {
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
    const auto& xShape = x->GetViewShape();
    if (xShape.GetDimNum() != 2 || x->GetDataType() != op::DataType::DT_BF16) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto t = xShape.GetDim(0);
    const auto h = xShape.GetDim(1);
    const auto& qrShape = qr->GetViewShape();
    const auto& wqShape = wqBNz->GetViewShape();
    const auto& wShape = wW->GetViewShape();
    const auto& wkShape = wK->GetViewShape();
    if (t < 0 || t > 1048576 || qrShape.GetDimNum() != 2 || wqShape.GetDimNum() != 2 ||
        wShape.GetDimNum() != 2 || wkShape.GetDimNum() != 2) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto r = qrShape.GetDim(1);
    const auto width = wqShape.GetDim(1);
    const auto heads = wShape.GetDim(0);
    const auto d = wkShape.GetDim(1);
    if (heads <= 0 || width <= 0 || width % heads != 0 || d <= 0 ||
        !HasShape(qr, {t, r}) || !HasShape(wqBNz, {r, width}) ||
        !HasShape(wqBScale, {width}) || !HasShape(wW, {heads, h}) ||
        !HasShape(q, {t, heads, width / heads}) || !HasShape(qDescale, {t, heads}) ||
        !HasShape(weights, {t, heads}) || q->GetDataType() != op::DataType::DT_INT8 ||
        qDescale->GetDataType() != op::DataType::DT_FLOAT16 || weights->GetDataType() != op::DataType::DT_FLOAT) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (t == 0) {
        auto owner = CREATE_EXECUTOR();
        if (owner.get() == nullptr) {
            return ACLNN_ERR_INNER_CREATE_EXECUTOR;
        }
        owner->AbandonCache(true);
        owner.ReleaseTo(outExecutor);
        return ACLNN_SUCCESS;
    }
    // Only the token-aligned TH Compressor path can reuse this [T,D] latent directly.
    if (cmpRatio != 2 || coff != 1 || cacheMode != 2 || gradEnabled || cuSeqlens == nullptr ||
        cuSeqlens->GetViewShape().GetDimNum() != 1 || state->GetViewShape().GetDimNum() != 3 ||
        !HasShape(wkv, {d, h}) || !HasShape(wgate, {d, h}) || !HasShape(gamma, {d}) ||
        !HasShape(cacheIndex, {t, 2}) || !IsNzWeight(wqBNz, r, width) || !HasDenseStrides(state, 1)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (const auto* tensor : {x, qr, wqBScale, wW, sin, cos, wkv, wgate, gamma,
            wK, gammaK, cacheIndex, blockTable, cuSeqlens, seqused, startPos, ape, q, qDescale, weights}) {
        if (!HasDenseStrides(tensor)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    for (const auto* tensor : {key, scale, longKv}) {
        if (tensor->GetStorageFormat() != op::Format::FORMAT_ND) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const auto stateStride = state->GetViewStrides()[0];
    // The Compressor host tiling reads this integer attribute as a signed int.
    if (stateStride > std::numeric_limits<int32_t>::max()) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto batches = cuSeqlens->GetViewShape().GetDim(0) - 1;
    if (batches <= 0 || batches > 4096 || !HasShape(blockTable, {batches})) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const float wScale = static_cast<float>(softmaxScale / std::sqrt(static_cast<double>(heads)));
    const float eps = static_cast<float>(normEps);
    if (!std::isfinite(wScale) || !std::isfinite(eps) || eps <= 0.F) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto auxRows = t / cmpRatio + batches;
    auto owner = CREATE_EXECUTOR();
    auto* executor = owner.get();
    if (executor == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    // The manually assigned QW offsets are per executor; avoid caching an
    // incomplete workspace plan before the scratch region has been added.
    executor->AbandonCache(true);
    const auto* activationQ = executor->AllocTensor({t, r}, op::DataType::DT_INT8);
    const auto* activationScale = executor->AllocTensor({t}, op::DataType::DT_FLOAT);
    const auto* qb = executor->AllocTensor({t, width}, op::DataType::DT_BF16);
    const auto* wb = executor->AllocTensor({t, heads}, op::DataType::DT_BF16);
    const auto* latent = executor->AllocTensor({t, d}, op::DataType::DT_BF16);
    const auto* scores = executor->AllocTensor({auxRows, coff * cmpRatio, d}, op::DataType::DT_FLOAT);
    const auto* kv = executor->AllocTensor({auxRows, coff * cmpRatio, d}, op::DataType::DT_FLOAT);
    for (const auto* tensor : {activationQ, activationScale, qb, wb, latent, scores, kv}) {
        if (tensor == nullptr) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    // The QW tiler needs logical dimensions, while the device still reads the
    // original NZ data. Apply that metadata only to an executor-owned view.
    auto* logicalWeight = executor->CreateView(wqBNz, wqBNz->GetViewShape(), wqBNz->GetViewShape(),
                                              wqBNz->GetViewStrides(), wqBNz->GetViewOffset());
    if (logicalWeight == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    logicalWeight->SetOriginalShape(wqBNz->GetViewShape());
    logicalWeight->SetStorageShape(wqBNz->GetViewShape());
    logicalWeight->SetStorageFormat(wqBNz->GetStorageFormat());
    auto status = ADD_TO_LAUNCHER_LIST_AICORE(FiIndexerPrologueQWPrequantized,
        OP_INPUT(qr, activationQ, logicalWeight, logicalWeight, wqBScale, activationScale, qb, x, wW, wb, sin, cos),
        OP_OUTPUT(q, qDescale, weights), OP_ATTR(wScale));
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = ADD_TO_LAUNCHER_LIST_AICORE(Compressor,
        OP_INPUT(x, wkv, wgate, state, gamma, ape, blockTable, cuSeqlens, seqused, startPos),
        OP_OUTPUT(latent, state, scores, kv), OP_ATTR(cmpRatio, coff, cacheMode, stateStride, gradEnabled));
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    // Keep the physical strides and offset while presenting the logical shape
    // to the tiler. Both input and output use the exact same view object.
    const auto cacheView = [executor](const aclTensor* tensor) -> aclTensor* {
        auto* view = executor->CreateView(tensor, tensor->GetViewShape(), tensor->GetStorageShape(),
                                          tensor->GetViewStrides(), tensor->GetViewOffset());
        if (view != nullptr) {
            view->SetOriginalShape(tensor->GetViewShape());
            view->SetStorageShape(tensor->GetViewShape());
            view->SetViewStrides(tensor->GetViewStrides());
        }
        return view;
    };
    auto* keyView = cacheView(key);
    auto* scaleView = cacheView(scale);
    auto* longView = cacheView(longKv);
    if (keyView == nullptr || scaleView == nullptr || longView == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    status = ADD_TO_LAUNCHER_LIST_AICORE(FiIndexerPrologueK,
        OP_INPUT(latent, wK, gammaK, sin, cos, cacheIndex, keyView, scaleView, longView),
        OP_OUTPUT(keyView, scaleView, longView), OP_ATTR(eps));
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    uint64_t workspaceEnd = executor->GetWorkspaceSize();
    if (!AssignScratch(activationQ, sizeof(int8_t), workspaceEnd) ||
        !AssignScratch(activationScale, sizeof(float), workspaceEnd) ||
        !AssignScratch(qb, sizeof(uint16_t), workspaceEnd) ||
        !AssignScratch(wb, sizeof(uint16_t), workspaceEnd)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    *workspaceSize = workspaceEnd;
    owner.ReleaseTo(outExecutor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnFiMegaCompressor(void* workspace, uint64_t workspaceSize,
                                           aclOpExecutor* executor, aclrtStream stream)
{
    InitL2Phase2Context("aclnnFiMegaCompressor", executor);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
