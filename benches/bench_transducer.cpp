#include <cstdint>
#include <ranges>

__attribute__((noinline))
int64_t run_transducer(int64_t iters, int64_t seed) {
    auto pipeline = std::views::iota(int64_t{0}, iters)
        | std::views::drop_while([](int64_t x) { return x < 16; })
        | std::views::filter([seed](int64_t x) {
            uint64_t m = (static_cast<uint64_t>(x) * 2654435761ULL) >> 16;
            return ((static_cast<int64_t>(m) ^ seed) & 1) == 0;
        })
        | std::views::transform([](int64_t x) {
            int64_t m = static_cast<int64_t>(static_cast<uint64_t>(x) * 2246822519ULL);
            return (m ^ (x >> 7)) & 65535;
        });

    uint64_t acc = 0;
    for (int64_t y : pipeline) {
        acc += static_cast<uint64_t>(y);
    }
    return static_cast<int64_t>(acc & 127ULL);
}

int main() {
    volatile int64_t iters = 200000000LL;
    volatile int64_t seed = 42LL;
    return static_cast<int>(run_transducer(iters, seed));
}
