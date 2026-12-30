// Conditional draws from a sparse proposal. All probabilities of tokens
// outside the proposal remain untouched until the final normalization.
#pragma once

#include <cstdint>

namespace basalt::kernels {

constexpr int kProposalTop = 16;

struct DraftChildren {
    // Children in draw order. A zero node ends the row. Shrinking a
    // verification window drops a suffix of the list.
    uint8_t node[kProposalTop];
    uint8_t rank[kProposalTop];
};

#ifdef __CUDACC__
#define BASALT_REJECT_HD __host__ __device__
#else
#define BASALT_REJECT_HD
#endif

// Sample siblings without replacement. Each rejection removes the overlap
// of the current target and the conditional proposal. Keep that overlap in
// the original units of p so the full vocabulary only needs one final scan.
// The target callback gives the filtered probability at a proposal rank.
// The draw callback uses a distinct keep uniform for every sibling.
template<class Target, class Keep>
BASALT_REJECT_HD inline int accept_child(const DraftChildren& list, int width, const float* weights, int count,
                                         Target target, Keep keep, double* removed) {
    double mass = 1.;
    double left[kProposalTop];
    unsigned used = 0;
    for (int j = 0; j < count; ++j) {
        removed[j] = 0.;
        left[j] = target(j);
    }
    for (int i = 0; i < count && list.node[i] && list.node[i] < width; ++i) {
        const int chosen = list.rank[i];
        double sum = 0.;
        for (int j = 0; j < count; ++j)
            if (!(used & (1u << j))) sum += weights[j];
        if (chosen >= count || (used & (1u << chosen)) || !(sum > 0.) || !(weights[chosen] > 0.)) break;
        const double factor = mass / sum;
        const double q = weights[chosen] * factor;
        if (left[chosen] >= q || keep(i) * q < left[chosen]) return chosen;
        double overlap = 0.;
        for (int j = 0; j < count; ++j) {
            if (used & (1u << j)) continue;
            const double take = weights[j] * factor;
            const double delta = take < left[j] ? take : left[j];
            removed[j] += delta;
            left[j] -= delta;
            overlap += delta;
        }
        mass -= overlap;
        if (!(mass > 0.)) break;
        used |= 1u << chosen;
    }
    return -1;
}

#undef BASALT_REJECT_HD

}  // namespace basalt::kernels
