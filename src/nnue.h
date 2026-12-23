#ifndef NNUE_H
#define NNUE_H

#include "types.h"
#include <cstdint>
#include <string>

class Board;

namespace NNUE {
    constexpr int INPUT_SIZE        = 768;
    constexpr int NUM_INPUT_BUCKETS = 8;
    constexpr int FEATURE_SIZE      = INPUT_SIZE * NUM_INPUT_BUCKETS; // 6144
    constexpr int HIDDEN_SIZE       = 768;
    constexpr int NUM_BUCKETS       = 8;

    constexpr int QA         = 255;
    constexpr int QB         = 64;
    constexpr int EVAL_SCALE = 100;

    // V9 Deep Pairwise constants (dual-format alongside legacy v5)
    constexpr int   V9_FT_SIZE               = 512;
    constexpr int   V9_PAIRWISE_SIZE         = V9_FT_SIZE / 2;       // 256
    constexpr int   V9_L1_IN                 = V9_PAIRWISE_SIZE * 2; // 512
    constexpr int   V9_L1_OUT                = 16;
    constexpr int   V9_L2_IN                 = V9_L1_OUT * 2;        // 32 (SCReLU + CReLU)
    constexpr int   V9_L2_OUT                = 32;
    constexpr int   V9_Q_L1                  = 64;
    constexpr float V9_DEFAULT_NETWORK_SCALE = 100.0f;

    // 32 half-board squares (files A-D, ranks 1-8) -> 8 mirrored king input buckets (0..7)
    constexpr int BUCKET_LAYOUT[32] = {
        0, 1, 2, 3,
        4, 4, 5, 5,
        6, 6, 6, 6,
        6, 6, 6, 6,
        7, 7, 7, 7,
        7, 7, 7, 7,
        7, 7, 7, 7,
        7, 7, 7, 7
    };

    inline uint8_t king_bucket_hm(Color perspective, Square ksq) {
        int ksq_p = (perspective == WHITE) ? static_cast<int>(ksq) : (static_cast<int>(ksq) ^ 56);
        int hm_bit = (ksq_p & 4) ? 1 : 0;
        int mirrored_ksq = ksq_p ^ (hm_bit ? 7 : 0);
        int half_idx = ((mirrored_ksq >> 3) << 2) | (mirrored_ksq & 3);
        return static_cast<uint8_t>((BUCKET_LAYOUT[half_idx] << 1) | hm_bit);
    }

    struct alignas(64) Accumulator {
        int16_t w[HIDDEN_SIZE];
        int16_t b[HIDDEN_SIZE];
    };

    struct DirtyPiece {
        struct Change {
            uint8_t pc;
            uint8_t sq;
        };
        Change add[2];
        Change sub[2];
        uint8_t num_add = 0;
        uint8_t num_sub = 0;
        bool refresh[2] = {false, false};
    };

    struct alignas(32) FinnyEntry {
        int16_t accum[HIDDEN_SIZE];
        U64 pieces[12] = {};
        uint32_t gen = 0;
    };

    struct FinnyTable {
        FinnyEntry entries[2][NUM_INPUT_BUCKETS * 2];
    };

    bool init(const std::string& filename);
    bool init_memory(const void* data, std::size_t size, const char* label = "<memory>");
    bool init_embedded();
    bool is_loaded();
    bool is_enabled();
    void set_enabled(bool enabled);
    void set_v9_scale(int scale);
    uint32_t current_generation();

    void refresh_accumulator(const Board& board, Accumulator& accum);
    void refresh_perspective(const Board& board, Color perspective, FinnyTable& finny, Accumulator& accum);
    void apply_dirty_perspective(Color perspective, Square king_sq,
                                 const Accumulator& src, Accumulator& dst,
                                 const DirtyPiece& dirty);

    int evaluate(const Board& board, const Accumulator& accum);
}

#endif
