#ifndef EVAL_H
#define EVAL_H

#include "board.h"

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

    int evaluate(const Board& board);
}

#endif
