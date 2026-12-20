#ifndef EVAL_H
#define EVAL_H

#include "board.h"
#include <algorithm>

namespace Eval {
    extern const int PieceValueMG[6];
    extern const int PieceValueEG[6];

    // Exposed so Board::add_piece_value/remove_piece_value (board.cpp) can
    // maintain the incremental material+PST totals without eval.cpp having
    // to duplicate that bookkeeping. board.h itself does not depend on this
    // header -- only board.cpp includes eval.h, so this stays a one-way
    // dependency (Board's public interface is unaffected).
    extern const int* mg_table[6];
    extern const int* eg_table[6];
    int get_sq(Color c, Square sq);

    struct PawnEntry {
        U64 key = 0;
        int mg[2] = {0, 0};
        int eg[2] = {0, 0};
        U64 passed[2] = {0, 0};
    };
    constexpr int PAWN_TABLE_BITS = 14;
    constexpr size_t PAWN_TABLE_SIZE = size_t(1) << PAWN_TABLE_BITS;
    constexpr U64 PAWN_TABLE_MASK = PAWN_TABLE_SIZE - 1;

    int evaluate(const Board& board, PawnEntry* pawn_table = nullptr, bool apply_fifty_move = true);
    inline int apply_fifty_move_scale(int eval, int half_moves) {
        if (NNUE::is_enabled() && half_moves > 10) {
            eval = eval * (200 - (std::min(half_moves, 100) - 10)) / 200;
        }
        return eval;
    }
}

#endif
