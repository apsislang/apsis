#include <cstdint>
#include <cstdlib>

__attribute__((noinline))
int64_t lcg_work(int64_t iters, int64_t seed) {
    int64_t state = seed;
    int64_t acc = 0;
    for (int64_t i = 0; i < iters; ++i) {
        state = ((state * 1103515245LL) + 12345LL) & 2147483647LL;
        if ((state & 1) == 0) {
            acc += (state >> 3) & 255;
        } else {
            acc -= (state >> 4) & 127;
        }
    }
    return acc & 127;
}

int main() {
    volatile int64_t iters = 200000000LL;
    volatile int64_t seed = 42LL;
    return static_cast<int>(lcg_work(iters, seed));
}
