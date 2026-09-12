#ifndef NNUE_H
#define NNUE_H

#include "types.h"
#include <string>

class Board;

namespace NNUE {
    // Kich thuoc dau ra cua Feature Transformer cho MOI ben (HalfDimensions).
    // 1024 -- chung minh bang chinh ft_hash trong file mang:
    //   ft_hash = hash(HalfKAv2_hm) ^ (HalfDim * 2) = 0x7f234cb8 ^ 0x800 = 0x7f2344b8
    constexpr int FEATURE_TRANSFORMER_HALFDIM = 1024;
    constexpr int PSQT_BUCKETS = 8;

    struct Accumulator {
        int16_t w[FEATURE_TRANSFORMER_HALFDIM];
        int16_t b[FEATURE_TRANSFORMER_HALFDIM];
        int32_t pw[PSQT_BUCKETS];
        int32_t pb[PSQT_BUCKETS];
    };

    bool init(const std::string& filename);
    bool is_loaded();

    void refresh_accumulator(const Board& board, Accumulator& accum);
    void update_accumulator_piece(Accumulator& accum, Square w_ksq, Square b_ksq, Square sq, Piece pt, bool is_add);

    int evaluate(const Board& board, const Accumulator& accum);
}

#endif
