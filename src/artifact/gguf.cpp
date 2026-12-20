// proto/artifact/gguf.cpp — GGUF file reader implementation.
#include "proto/artifact/gguf.h"
#include "proto/artifact/quants.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <cstdio>
#include <stdexcept>

namespace proto::artifact {

namespace {

// Byte reader over the mapped file.
struct Reader {
    const uint8_t* p;
    size_t size;
    size_t pos = 0;

    uint8_t u8() {
        if (pos + 1 > size) throw std::runtime_error("gguf: unexpected end");
        return p[pos++];
    }
    uint32_t u32() {
        if (pos + 4 > size) throw std::runtime_error("gguf: unexpected end");
        uint32_t v;
        std::memcpy(&v, p + pos, 4);
        pos += 4;
        return v;
    }
    uint64_t u64() {
        if (pos + 8 > size) throw std::runtime_error("gguf: unexpected end");
        uint64_t v;
        std::memcpy(&v, p + pos, 8);
        pos += 8;
        return v;
    }
    float f32() {
        uint32_t v = u32();
        float f;
        std::memcpy(&f, &v, 4);
        return f;
    }
    bool boolean() { return u8() != 0; }
    std::string str() {
        uint64_t n = u64();
        if (pos + n > size) {
            throw std::runtime_error("gguf: bad string length " + std::to_string(n) +
                                     " at pos " + std::to_string(pos) +
                                     " (size " + std::to_string(size) + ")");
        }
        std::string s(reinterpret_cast<const char*>(p + pos), static_cast<size_t>(n));
        pos += static_cast<size_t>(n);
        return s;
    }
};

GgmlType to_ggml_type(uint32_t t) {
    switch (t) {
        case 0: return GgmlType::F32;
        case 1: return GgmlType::F16;
        case 2: return GgmlType::Q4_0;
        case 3: return GgmlType::Q4_1;
        case 6: return GgmlType::Q5_0;
        case 7: return GgmlType::Q5_1;
        case 8: return GgmlType::Q8_0;
        case 10: return GgmlType::Q2_K;
        case 11: return GgmlType::Q3_K;
        case 12: return GgmlType::Q4_K;
        case 13: return GgmlType::Q5_K;
        case 14: return GgmlType::Q6_K;
        case 15: return GgmlType::Q8_K;
        case 16: return GgmlType::IQ2_XXS;
        case 17: return GgmlType::IQ2_XS;
        case 18: return GgmlType::IQ3_XXS;
        case 19: return GgmlType::IQ1_S;
        case 20: return GgmlType::IQ4_NL;
        case 21: return GgmlType::IQ3_S;
        case 22: return GgmlType::IQ2_S;
        case 23: return GgmlType::IQ4_XS;
        case 29: return GgmlType::IQ1_M;
        case 30: return GgmlType::BF16;
        default: return GgmlType::F32;
    }
}

Json read_value(Reader& r, uint32_t t) {
    switch (t) {
        case 0: return Json(static_cast<double>(static_cast<int8_t>(r.u8())));
        case 1: return Json(static_cast<double>(r.u8()));
        case 2: {
            // int16: 2 bytes
            uint16_t v;
            std::memcpy(&v, r.p + r.pos, 2);
            r.pos += 2;
            return Json(static_cast<double>(static_cast<int16_t>(v)));
        }
        case 3: {
            // uint16: 2 bytes
            uint16_t v;
            std::memcpy(&v, r.p + r.pos, 2);
            r.pos += 2;
            return Json(static_cast<double>(v));
        }
        case 4: return Json(static_cast<double>(static_cast<int32_t>(r.u32())));
        case 5: return Json(static_cast<double>(r.u32()));
        case 6: return Json(static_cast<double>(r.f32()));
        case 7: return Json(r.boolean());
        case 8: return Json(r.str());
        case 9: {
            uint32_t et = r.u32();
            uint64_t n = r.u64();
            Json a = Json::array();
            for (uint64_t i = 0; i < n; ++i) a.push_back(read_value(r, et));
            return a;
        }
        case 10: return Json(static_cast<double>(r.u64()));  // UINT64
        case 11: return Json(static_cast<double>(static_cast<int64_t>(r.u64())));  // INT64
        case 12: {  // FLOAT64
            uint64_t v;
            std::memcpy(&v, r.p + r.pos, 8);
            r.pos += 8;
            double d;
            std::memcpy(&d, &v, 8);
            return Json(d);
        }
        default:
            throw std::runtime_error("gguf: unknown value type " + std::to_string(t));
    }
}

uint64_t tensor_bytes(const TensorInfo& t) {
    auto lay = block_layout(t.type);
    if (lay.elem_size == 0) return 0;
    return t.numel() * lay.type_size / lay.elem_size;
}

}  // namespace

GgufFile::~GgufFile() {
    for (auto& s : shards_) {
        if (s.map && s.map != MAP_FAILED) munmap(s.map, s.size);
        if (s.fd >= 0) close(s.fd);
    }
    shards_.clear();
    // Back-compat for the old single-map fields.
    if (map_ && map_ != MAP_FAILED && (shards_.empty())) munmap(map_, map_size_);
    if (fd_ >= 0) close(fd_);
}

std::vector<std::string> GgufFile::resolve_shards(const std::string& path) {
    // Detect llama.cpp split naming: <base>-00001-of-00002.gguf etc.
    auto pos_of = path.find("-of-");
    if (pos_of == std::string::npos) return {path};
    if (pos_of == 0) return {path};
    // The '-' that starts the `-0000N` segment is immediately before `-of-`.
    auto seg = path.rfind('-', pos_of - 1);
    if (seg == std::string::npos) return {path};

    // Parse the total count (with its original zero-padding) from `-of-XXXXX...`.
    size_t p = pos_of + 4;  // skip "-of-"
    size_t num_start = p;
    while (p < path.size() && isdigit(static_cast<unsigned char>(path[p]))) ++p;
    if (p == num_start) return {path};
    std::string total_str = path.substr(num_start, p - num_start);  // e.g. "00002"
    uint64_t total = std::stoull(total_str);
    if (total == 0 || total > 100000) return {path};

    std::string prefix = path.substr(0, seg);   // everything before `-0000N`
    std::string suffix = path.substr(p);         // everything after the digits, e.g. ".gguf"
    size_t width = total_str.size();             // preserve zero-padding width

    std::vector<std::string> out;
    out.reserve(total);
    char idxbuf[32];
    for (uint64_t i = 1; i <= total; ++i) {
        std::snprintf(idxbuf, sizeof(idxbuf), "-%0*llu-of-", static_cast<int>(width),
                      static_cast<unsigned long long>(i));
        out.push_back(prefix + idxbuf + total_str + suffix);
    }
    return out;
}

GgufFile::Shard GgufFile::open_shard(const std::string& path, int shard_index,
                                     std::vector<TensorInfo>& tensors_out,
                                     std::unordered_map<std::string, size_t>& index_out,
                                     bool merge_kv) {
    Shard s;
    s.path = path;
    s.fd = ::open(path.c_str(), O_RDONLY);
    if (s.fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    if (fstat(s.fd, &st) != 0) throw std::runtime_error("gguf: fstat failed " + path);
    s.size = static_cast<size_t>(st.st_size);
    s.map = mmap(nullptr, s.size, PROT_READ, MAP_PRIVATE, s.fd, 0);
    if (s.map == MAP_FAILED) throw std::runtime_error("gguf: mmap failed " + path);

    Reader r{static_cast<const uint8_t*>(s.map), s.size, 0};
    uint32_t magic = r.u32();
    if (magic != 0x46554747) throw std::runtime_error("gguf: bad magic in " + path);
    uint32_t version = r.u32();
    uint64_t n_tensors = r.u64();
    uint64_t n_kv = r.u64();
    if (shard_index == 0) {
        version_ = version;
        n_kv_ = n_kv;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.str();
        uint32_t type = r.u32();
        if (merge_kv || shard_index == 0) kv_[key] = read_value(r, type);
        else read_value(r, type);  // parse-and-discard for non-primary shards
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        t.name = r.str();
        uint64_t ndim = r.u32();
        for (uint64_t d = 0; d < ndim; ++d) t.shape.push_back(static_cast<int64_t>(r.u64()));
        uint32_t gtype = r.u32();
        t.type = to_ggml_type(gtype);
        t.offset = r.u64();
        t.shard = shard_index;
        index_out[t.name] = tensors_out.size();
        tensors_out.push_back(std::move(t));
    }

    // The tensor data section starts right after the tensor table, padded up to
    // GGUF_DEFAULT_ALIGNMENT (32) bytes — matching llama.cpp's gguf loader.
    // Tensor `offset` values are relative to this data-section start.
    const uint64_t alignment = 32;
    s.data_base = (r.pos + alignment - 1) & ~(alignment - 1);
    return s;
}

void GgufFile::open(const std::string& path) {
    path_ = path;
    std::vector<std::string> shards = resolve_shards(path);

    uint64_t min_off = ~0ULL;
    uint64_t max_end = 0;
    for (size_t i = 0; i < shards.size(); ++i) {
        Shard s = open_shard(shards[i], static_cast<int>(i), tensors_, tensor_index_,
                             /*merge_kv=*/true);
        shards_.push_back(std::move(s));
    }
    if (shards_.empty()) throw std::runtime_error("gguf: no shards loaded");

    // Back-compat single-map fields point at shard 0.
    fd_ = shards_[0].fd;
    map_ = shards_[0].map;
    map_size_ = shards_[0].size;
    n_tensors_ = tensors_.size();

    for (const auto& t : tensors_) {
        min_off = std::min(min_off, t.offset);
        uint64_t end = t.offset + tensor_bytes(t);
        max_end = std::max(max_end, end);
    }
    data_start_ = (tensors_.empty() ? 0 : min_off);
    data_size_ = max_end;
}

const Json* GgufFile::kv(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

std::string GgufFile::kv_string(const std::string& key, const std::string& def) const {
    const Json* v = kv(key);
    return (v && v->is_string()) ? v->as_string() : def;
}

int64_t GgufFile::kv_int(const std::string& key, int64_t def) const {
    const Json* v = kv(key);
    return (v && v->is_number()) ? static_cast<int64_t>(v->as_number()) : def;
}

double GgufFile::kv_float(const std::string& key, double def) const {
    const Json* v = kv(key);
    return (v && v->is_number()) ? v->as_number() : def;
}

bool GgufFile::kv_bool(const std::string& key, bool def) const {
    const Json* v = kv(key);
    return (v && v->is_bool()) ? v->as_bool() : def;
}

const std::vector<Json>& GgufFile::kv_array(const std::string& key) const {
    static const std::vector<Json> empty;
    const Json* v = kv(key);
    return (v && v->is_array()) ? v->as_array() : empty;
}

const TensorInfo* GgufFile::tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const uint8_t* GgufFile::tensor_data(const TensorInfo& t) const {
    int idx = t.shard;
    if (idx < 0 || static_cast<size_t>(idx) >= shards_.size()) return nullptr;
    const auto& s = shards_[static_cast<size_t>(idx)];
    if (!s.map || s.map == MAP_FAILED) return nullptr;
    // Tensor offsets are relative to the data-section start of the owning shard.
    return static_cast<const uint8_t*>(s.map) + s.data_base + t.offset;
}

TensorView GgufFile::tensor_view(const std::string& name) const {
    const TensorInfo* t = tensor(name);
    if (!t) return TensorView();
    const uint8_t* data = tensor_data(*t);
    if (!data) return TensorView();
    int idx = t->shard;
    size_t cap = (idx >= 0 && static_cast<size_t>(idx) < shards_.size())
                     ? shards_[static_cast<size_t>(idx)].size
                     : data_size_;
    return TensorView(*t, data, cap);
}

std::vector<std::string> GgufFile::names_with_prefix(const std::string& prefix) const {
    std::vector<std::string> out;
    for (const auto& t : tensors_) {
        if (t.name.compare(0, prefix.size(), prefix) == 0) out.push_back(t.name);
    }
    return out;
}

// Free-function value reader (exposed in header for tools).
Json gguf_read_value(uint32_t t, const uint8_t* data, size_t size, size_t& pos) {
    Reader r{data, size, pos};
    Json v = read_value(r, t);
    pos = r.pos;
    return v;
}

}  // namespace proto::artifact
