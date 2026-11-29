#ifndef NNUE_H
#define NNUE_H

#include "types.h"
#include <cstdint>
#include <string>

class Board;

namespace NNUE {
    constexpr int INPUT_SIZE  = 768;
    constexpr int HIDDEN_SIZE = 512;
    constexpr int NUM_BUCKETS = 8;

    constexpr int QA         = 255;
    constexpr int QB         = 64;
    constexpr int EVAL_SCALE = 100;

    struct alignas(32) Accumulator {
        int16_t w[HIDDEN_SIZE];
        int16_t b[HIDDEN_SIZE];
        uint32_t gen = 0;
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
    };

    bool init(const std::string& filename);
    bool init_memory(const void* data, std::size_t size, const char* label = "<memory>");
    bool init_embedded();
    bool is_loaded();
    bool is_enabled();
    void set_enabled(bool enabled);
    uint32_t current_generation();

    void refresh_accumulator(const Board& board, Accumulator& accum);
    void apply_dirty(const Accumulator& src, Accumulator& dst, const DirtyPiece& dirty);

    int evaluate(const Board& board, const Accumulator& accum);
}

#endif
