#include <cstdint>
#include <exception>
#include "avx512-64bit-argsort.hpp"

extern "C" int td2rs_np1264_argsort_i64_avx512(
        int64_t *values, int64_t *indices, int64_t n) {
    if (n < 0 || (n > 0 && (values == nullptr || indices == nullptr))) {
        return 1;
    }
    try {
        for (int64_t i = 0; i < n; ++i) {
            indices[i] = i;
        }
        avx512_argsort<int64_t>(values, indices, n);
        return 0;
    }
    catch (...) {
        return 2;
    }
}
