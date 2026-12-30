// The engine's inference timer must use the same time base throughout a request.
#include "basalt/platform/elapsed_clock.hpp"

#include <cstdio>

int main() {
    using Clock = basalt::platform::ElapsedClock;
    static_assert(Clock::is_steady);
    auto previous = Clock::now();
    for (int i = 0; i < 256; ++i) {
#if defined(__linux__) && defined(CLOCK_MONOTONIC_RAW)
        timespec before{}, after{};
        const bool raw = ::clock_gettime(CLOCK_MONOTONIC_RAW, &before) == 0;
#endif
        const auto current = Clock::now();
        if (current < previous) {
            std::puts("inference timer moved backwards");
            return 1;
        }
#if defined(__linux__) && defined(CLOCK_MONOTONIC_RAW)
        if (raw) {
            const auto time = [](timespec t) {
                return std::chrono::seconds(t.tv_sec) + std::chrono::nanoseconds(t.tv_nsec);
            };
            if (::clock_gettime(CLOCK_MONOTONIC_RAW, &after) != 0 ||
                current.time_since_epoch() < time(before) || current.time_since_epoch() > time(after)) {
                std::puts("inference timer outside raw interval");
                return 1;
            }
        }
#endif
        previous = current;
    }
    std::puts("inference timer passed");
    return 0;
}
