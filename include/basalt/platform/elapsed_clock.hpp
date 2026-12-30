// The clock for measuring elapsed inference time. The system can slew
// CLOCK_MONOTONIC while synchronizing a guest's clock with its host.
#pragma once

#include "basalt/platform/clock.hpp"

#if defined(__linux__)
#include <time.h>
#endif

namespace basalt::platform {

#if defined(__linux__) && defined(CLOCK_MONOTONIC_RAW)
struct ElapsedClock {
    using duration = std::chrono::nanoseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<ElapsedClock>;
    static constexpr bool is_steady = true;

    static time_point now() noexcept {
        // Select the source once so the start and end have the same epoch.
        static const clockid_t id = [] {
            timespec probe{};
            return ::clock_gettime(CLOCK_MONOTONIC_RAW, &probe) == 0 ? CLOCK_MONOTONIC_RAW : CLOCK_MONOTONIC;
        }();
        timespec t{};
        ::clock_gettime(id, &t);
        return time_point(std::chrono::seconds(t.tv_sec) + duration(t.tv_nsec));
    }
};
#else
using ElapsedClock = std::chrono::steady_clock;
#endif

}  // namespace basalt::platform
