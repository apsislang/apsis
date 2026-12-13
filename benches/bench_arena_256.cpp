#include <cstdint>
#include <vector>

__attribute__((noinline))
int64_t reduce_vec(const std::vector<int64_t>& a, int64_t n) {
    int64_t sum = 0;
    for (int64_t j = 0; j < n; ++j) {
        sum += a[j] ^ a[(n - 1) - j];
    }
    return sum;
}

__attribute__((noinline))
int64_t run_frame(int64_t seed) {
    std::vector<int64_t> a;
    a.reserve(256);
    int64_t s = seed;
    for (int64_t i = 0; i < 256; ++i) {
        s = s * 1664525LL + 1013904223LL;
        a.push_back(s & 65535LL);
    }
    return reduce_vec(a, 256);
}

int main() {
    volatile int64_t frames = 500000LL;
    int64_t acc = 0;
    for (int64_t f = 0; f < frames; ++f) {
        acc += run_frame(f + 1);
    }
    return static_cast<int>(acc & 127);
}
