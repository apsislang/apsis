#include <cstdint>

__attribute__((noinline))
int64_t scan_ndjson_swar(int64_t words, int64_t seed) {
    const uint64_t lo_ones = 0x0101010101010101ULL;
    const uint64_t hi_bits = 0x8080808080808080ULL;
    const uint64_t nl_pat = 10ULL * lo_ones;
    const uint64_t qt_pat = 34ULL * lo_ones;
    const uint64_t cl_pat = 58ULL * lo_ones;

    uint64_t state = static_cast<uint64_t>(seed);
    uint64_t matches = 0;
    for (int64_t i = 0; i < words; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint64_t w = (state & 0x7F7F7F7F7F7F7F7FULL) ^ 2459565876494606882ULL;

        uint64_t x_nl = w ^ nl_pat;
        uint64_t m_nl = (x_nl - lo_ones) & (~x_nl & hi_bits);

        uint64_t x_qt = w ^ qt_pat;
        uint64_t m_qt = (x_qt - lo_ones) & (~x_qt & hi_bits);

        uint64_t x_cl = w ^ cl_pat;
        uint64_t m_cl = (x_cl - lo_ones) & (~x_cl & hi_bits);

        uint64_t comb = ((m_nl | m_qt | m_cl) >> 7) & lo_ones;
        uint64_t cnt = ((comb * lo_ones) >> 56) & 15ULL;
        matches += cnt;
    }
    return static_cast<int64_t>(matches & 127ULL);
}

int main() {
    volatile int64_t words = 16000000LL;
    volatile int64_t seed = 1337LL;
    return static_cast<int>(scan_ndjson_swar(words, seed));
}
