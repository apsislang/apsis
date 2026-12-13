#include <cstdint>
#include <vector>

__attribute__((noinline))
int64_t frame_step(int64_t seed) {
    std::vector<int64_t> a;
    a.reserve(16);
    int64_t s = seed;
    for (int64_t i = 0; i < 16; ++i) {
        s = ((s * 1664525LL) + 1013904223LL) & 65535LL;
        a.push_back(s);
    }
    int64_t total = 0;
    for (int64_t j = 0; j < 16; ++j) {
        total += (a[j] ^ a[15 - j]) + j;
    }
    return total;
}

int main() {
    volatile int64_t frames = 2000000LL;
    int64_t acc = 0;
    for (int64_t f = 0; f < frames; ++f) {
        acc += frame_step(f + 1);
    }
    return static_cast<int>(acc & 127);
}
