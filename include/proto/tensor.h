// proto/tensor.h — weight tensor views over GGUF storage, with dequantization.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <memory>

namespace proto {

// GGUF element types (ggml_type enum subset we need; ggml.h values).
enum class GgmlType : int {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7,
    Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14,
    Q8_K = 15, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19,
    IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29,
    BF16 = 30,
};

struct TensorInfo {
    std::string name;
    std::vector<int64_t> shape;   // GGUF ne[]: shape[0] is the innermost dim (row length)
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0;          // byte offset into the owning shard's mapping
    int shard = 0;                // index into GgufFile::shards_ (0 for single file)

    // GGUF stores dims as ne[0] (innermost, contiguous) ... ne[n-1] (outermost).
    // A matrix is stored row-major with `cols()` values per row and `nrows()` rows,
    // where cols == ne[0] and rows == product(ne[1..]).
    uint64_t cols() const {
        return shape.empty() ? 0 : static_cast<uint64_t>(shape[0]);
    }
    uint64_t nrows() const {
        if (shape.size() < 2) return 1;
        uint64_t n = 1;
        for (size_t i = 1; i < shape.size(); ++i) n *= static_cast<uint64_t>(shape[i]);
        return n;
    }
    uint64_t numel() const {
        uint64_t n = 1;
        for (auto d : shape) n *= static_cast<uint64_t>(d);
        return n;
    }
};

// A resident view of one tensor: either a raw pointer into mmap'd GGUF data
// (quantized, decoded on demand) or an owned float buffer (already dequantized).
class TensorView {
public:
    TensorView() = default;
    TensorView(const TensorInfo& info, const uint8_t* data, size_t capacity)
        : info_(info), raw_(data), capacity_(capacity) {}

    const TensorInfo& info() const { return info_; }
    const std::string& name() const { return info_.name; }

    // Dequantized row access. For quantized tensors this decodes on the fly
    // (no allocation for the common single-use case via row_f32_into).
    // Returns pointer to `cols()` floats valid until next call for that tensor.
    const float* row(int64_t r);
    // Dequantize into caller buffer (must hold cols() floats).
    void row_f32_into(int64_t r, float* out) const;

    // Full dequantized buffer (owns memory). Used once per weight at load.
    const float* dequantized();

    float at(int64_t r, int64_t c) const { return row_f32(r)[c]; }
    const float* row_f32(int64_t r) const {
        // Ensure the scratch buffer is large enough BEFORE taking .data(),
        // otherwise row_f32_into would write through a null/stale pointer.
        size_t cols = static_cast<size_t>(info_.cols());
        if (row_buf_.size() < cols) row_buf_.resize(cols);
        row_f32_into(r, row_buf_.data());
        return row_buf_.data();
    }

    bool is_quantized() const;
    const uint8_t* raw_data() const { return raw_; }
    size_t raw_bytes() const { return capacity_; }

private:
    mutable TensorInfo info_;
    const uint8_t* raw_ = nullptr;
    size_t capacity_ = 0;
    mutable std::vector<float> row_buf_;
    mutable std::vector<float> full_buf_;
    mutable bool full_valid_ = false;
};

// Dequantize a block into floats. `dst` must hold enough space.
// Returns number of elements written (== block size).
size_t dequant_block(GgmlType type, const uint8_t* src, float* dst, size_t max_elems);

// Bytes per block and elements per block for a ggml type.
size_t ggml_type_block_bytes(GgmlType t);
size_t ggml_type_block_elems(GgmlType t);
size_t ggml_type_row_bytes(GgmlType t, size_t cols);

}  // namespace proto
