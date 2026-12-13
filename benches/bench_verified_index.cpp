#include <cstdint>
#include <vector>

__attribute__((noinline))
int64_t verified_walk(const int64_t* table, int64_t iters, int64_t seed) {
    int64_t idx = seed & 15;
    int64_t acc = 0;
    for (int64_t i = 0; i < iters; ++i) {
        int64_t val = table[idx];
        acc += val;
        idx = (val ^ i) & 15;
    }
    return acc & 127;
}

int main() {
    std::vector<int64_t> t(16);
    for (int64_t k = 0; k < 16; ++k) {
        t[k] = (k * 7 + 3) & 15;
    }
    volatile int64_t iters = 100000000LL;
    volatile int64_t seed = 5LL;
    return static_cast<int>(verified_walk(t.data(), iters, seed));
}
