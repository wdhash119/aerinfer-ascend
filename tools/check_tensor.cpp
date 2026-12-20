// tools/check_tensor.cpp — inspect one tensor: type, shape, first rows stats.
#include "proto/artifact/gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>

using namespace proto;
using namespace proto::artifact;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: check_tensor <file.gguf> <tensor-name>\n");
        return 1;
    }
    GgufFile f;
    f.open(argv[1]);
    const TensorInfo* t = f.tensor(argv[2]);
    if (!t) {
        std::fprintf(stderr, "not found: %s\n", argv[2]);
        return 2;
    }
    std::printf("name=%s type=%d shard=%d offset=%llu cols=%llu nrows=%llu shape=[",
                t->name.c_str(), static_cast<int>(t->type), t->shard,
                static_cast<unsigned long long>(t->offset),
                static_cast<unsigned long long>(t->cols()),
                static_cast<unsigned long long>(t->nrows()));
    for (size_t i = 0; i < t->shape.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long)t->shape[i]);
    std::printf("]\n");

    TensorView tv = f.tensor_view(argv[2]);
    const size_t cols = static_cast<size_t>(t->cols());
    const size_t nrows = static_cast<size_t>(t->nrows());
    std::vector<float> row(cols);
    for (int r = 0; r < 3; ++r) {
        tv.row_f32_into(r, row.data());
        float mn = 1e30f, mx = -1e30f;
        int nf = 0;
        for (float v : row) {
            if (!std::isfinite(v)) { ++nf; continue; }
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        std::printf("row %d: min=%.4g max=%.4g nonfinite=%d  first=[%.4g %.4g %.4g %.4g]\n",
                    r, mn, mx, nf, row[0], row[1], row[2], row[3]);
    }
    // full scan
    {
        float mn = 1e30f, mx = -1e30f;
        long long nf = 0;
        for (size_t r = 0; r < nrows; ++r) {
            tv.row_f32_into(static_cast<int64_t>(r), row.data());
            for (float v : row) {
                if (!std::isfinite(v)) { ++nf; continue; }
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        std::printf("scan: min=%.4g max=%.4g nonfinite=%lld of %zu\n", mn, mx, nf,
                    nrows * cols);
    }
    return 0;
}
