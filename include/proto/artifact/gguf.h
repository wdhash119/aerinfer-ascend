// proto/artifact/gguf.h — GGUF file reader: header, KV metadata, tensor table,
// mmap'd data access. Direct read, no conversion.
#pragma once

#include "proto/common.h"
#include "proto/tensor.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace proto::artifact {

struct GgufKv {
    // Scalar values as stored; arrays/strings kept as Json for convenience.
    Json value;
};

class GgufFile {
public:
    ~GgufFile();

    // Open and parse header + KV + tensor table. `path` may be a sharded file
    // (single file only here). Throws std::runtime_error on malformed files.
    void open(const std::string& path);

    const std::string& path() const { return path_; }

    // --- metadata -----------------------------------------------------------
    // Raw KV lookup. Returns nullptr when absent.
    const Json* kv(const std::string& key) const;
    std::string kv_string(const std::string& key, const std::string& def = "") const;
    int64_t kv_int(const std::string& key, int64_t def = 0) const;
    double kv_float(const std::string& key, double def = 0) const;
    bool kv_bool(const std::string& key, bool def = false) const;
    const std::vector<Json>& kv_array(const std::string& key) const;

    // --- tensors --------------------------------------------------------------
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* tensor(const std::string& name) const;
    // Pointer to the tensor's raw bytes (valid while file is open).
    const uint8_t* tensor_data(const TensorInfo& t) const;
    // Convenience: view for a named tensor (nullptr when missing).
    TensorView tensor_view(const std::string& name) const;

    size_t tensor_count() const { return tensors_.size(); }
    uint64_t data_size() const { return data_size_; }

    // All tensor names matching a prefix, e.g. "blk." or "blk.12.".
    std::vector<std::string> names_with_prefix(const std::string& prefix) const;

private:
    struct Shard {
        int fd = -1;
        void* map = nullptr;
        size_t size = 0;
        uint64_t data_base = 0;  // file offset where the tensor data section starts
                                 // (end of header/table, aligned to 32 bytes)
        std::string path;
    };

    // Open a single shard file, parse its header/KV/tensor table, and append
    // the tensors to `tensors_out` (recording shard index). Returns the Shard.
    Shard open_shard(const std::string& path, int shard_index,
                     std::vector<TensorInfo>& tensors_out,
                     std::unordered_map<std::string, size_t>& index_out,
                     bool merge_kv);
    // Resolve a base path to its shard files. Returns {base} when the file is
    // not sharded, or the ordered list of shard paths when it matches the
    // llama.cpp `-0000N-of-0000M` split convention.
    static std::vector<std::string> resolve_shards(const std::string& path);

    int fd_ = -1;                 // kept for single-shard compatibility
    void* map_ = nullptr;         // single-shard mapping (shards_[0].map)
    size_t map_size_ = 0;
    uint64_t data_start_ = 0;     // first tensor offset (end of table)
    uint64_t data_size_ = 0;      // end of the last tensor's bytes
    std::string path_;

    uint32_t version_ = 0;
    uint64_t n_tensors_ = 0;
    uint64_t n_kv_ = 0;

    std::vector<Shard> shards_;
    std::unordered_map<std::string, Json> kv_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

// Parse a GGUF value of type `t` from `data` at *pos, advancing pos.
Json gguf_read_value(uint32_t t, const uint8_t* data, size_t size, size_t& pos);

}  // namespace proto::artifact
