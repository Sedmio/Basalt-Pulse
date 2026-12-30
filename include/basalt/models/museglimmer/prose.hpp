// The optional near-tie policy applies to free text on the Glimmer EXL3
// tokenizer. Stop at a role boundary, a control token or a code fence.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

constexpr int kTextTokens = 200000;
constexpr int kTokenizerSize = 202048;
constexpr int kCodeFence = 1488;

// The tokenizer's ordinary BPE pieces precede the reserved range. An
// assistant message to the user is the sole eligible recipient. With a
// pre-tokenized plain prompt there may be no messages at all.
inline bool prose_context(const int32_t* tokens, size_t count, int anchor, int vocab) {
    constexpr int start = 200022, message = 200023, bos = 200000;
    constexpr int assistant = 140680, to = 328, user = 76976;
    if (vocab != kTokenizerSize || anchor < 0 || anchor >= kTextTokens || anchor == kCodeFence) return false;
    for (size_t i = count; i > 0; --i) {
        const int id = tokens[i - 1];
        if (id == kCodeFence || id < 0) return false;
        if (id == message)
            return i >= 5 && tokens[i - 5] == start && tokens[i - 4] == assistant &&
                   tokens[i - 3] == to && tokens[i - 2] == user;
        if (id >= kTextTokens) return i == 1 && id == bos;
    }
    return true;
}

}  // namespace basalt::models::museglimmer
