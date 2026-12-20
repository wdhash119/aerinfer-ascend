// proto/tensor.cpp — TensorView implementation.
#include "proto/tensor.h"
#include "proto/artifact/quants.h"

#include <cstring>

namespace proto {

using namespace artifact;

bool TensorView::is_quantized() const {
    switch (info_.type) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
            return false;
        default:
            return true;
    }
}

const float* TensorView::row(int64_t r) {
    row_f32_into(r, row_buf_.data());
    return row_buf_.data();
}

void TensorView::row_f32_into(int64_t r, float* out) const {
    size_t cols = static_cast<size_t>(info_.cols());
    if (!raw_) {
        std::memset(out, 0, cols * sizeof(float));
        return;
    }
    size_t row_bytes = ggml_type_row_bytes(info_.type, cols);
    const uint8_t* src = raw_ + static_cast<size_t>(r) * row_bytes;
    dequantize(info_.type, src, out, cols);
}

const float* TensorView::dequantized() {
    if (full_valid_) return full_buf_.data();
    size_t n = static_cast<size_t>(info_.numel());
    full_buf_.resize(n);
    if (raw_) {
        size_t total = static_cast<size_t>(info_.nrows()) * static_cast<size_t>(info_.cols());
        size_t row_bytes = ggml_type_row_bytes(info_.type, static_cast<size_t>(info_.cols()));
        for (size_t r = 0; r < static_cast<size_t>(info_.nrows()); ++r) {
            dequantize(info_.type, raw_ + r * row_bytes,
                       full_buf_.data() + r * static_cast<size_t>(info_.cols()),
                       static_cast<size_t>(info_.cols()));
        }
        (void)total;
    }
    full_valid_ = true;
    return full_buf_.data();
}

size_t dequant_block(GgmlType type, const uint8_t* src, float* dst, size_t max_elems) {
    return artifact::dequantize(type, src, dst, max_elems);
}

size_t ggml_type_block_bytes(GgmlType t) {
    return block_layout(t).type_size;
}

size_t ggml_type_block_elems(GgmlType t) {
    return block_layout(t).elem_size;
}

size_t ggml_type_row_bytes(GgmlType t, size_t cols) {
    auto lay = block_layout(t);
    if (lay.elem_size == 0) return cols * 4;
    // Blocks are laid out over the whole tensor; a row of `cols` values spans
    // ceil(cols / elem_size) blocks when cols is a multiple of elem_size,
    // otherwise partial blocks are packed. GGUF stores whole tensors blockwise;
    // for row access we assume cols is a multiple of the block element count
    // (true for the matrices we load). Otherwise fall back to a conservative
    // estimate.
    size_t blocks = (cols + lay.elem_size - 1) / lay.elem_size;
    return blocks * lay.type_size;
}

}  // namespace proto
