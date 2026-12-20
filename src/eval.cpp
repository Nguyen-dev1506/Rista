#include "eval.h"
#include "bitboard.h"
#include "magic.h"
#include "nnue.h"
#include <algorithm>
#include <cmath>

namespace Eval {
    const int PieceValueMG[6] = { 97, 336, 370, 485, 1027, 20000 };
    const int PieceValueEG[6] = { 136, 265, 293, 513,  944, 20000 };

    // Per-piece-type mobility weights, indexed like PieceValueMG/EG
    // (PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING).
    const int MobilityWeightMG[6] = { 0, 8, 5, 3, 0, 0 };
    const int MobilityWeightEG[6] = { 0, 3, 3, 4, 8, 0 };

    const int mg_pawn[64] = {
        0, 0, 0, 0, 0, 0, 0, 0,
        -40, 1, -12, -34, -34, -12, 1, -40,
        -35, -6, -16, -22, -22, -16, -6, -35,
        -39, -15, -12, -2, -2, -12, -15, -39,
        -33, -2, -5, 6, 6, -5, -2, -33,
        -28, 0, 26, 32, 32, 26, 0, -28,
        28, 68, 78, 66, 66, 78, 68, 28,
        0, 0, 0, 0, 0, 0, 0, 0
    };

    const int eg_pawn[64] = {
        0, 0, 0, 0, 0, 0, 0, 0,
        -36, -43, -38, -30, -30, -38, -43, -36,
        -41, -44, -46, -40, -40, -46, -44, -41,
        -32, -38, -47, -49, -49, -47, -38, -32,
        -17, -24, -35, -43, -43, -35, -24, -17,
        47, 47, 25, 17, 17, 25, 47, 47,
        140, 126, 102, 98, 98, 102, 126, 140,
        0, 0, 0, 0, 0, 0, 0, 0
    };

    const int mg_knight[64] = {
        -63, -14, -41, -23, -23, -41, -14, -63,
        -30, -31, -8, -1, -1, -8, -31, -30,
        -16, 11, 14, 16, 16, 14, 11, -16,
        -9, 14, 19, 23, 23, 19, 14, -9,
        8, 18, 44, 43, 43, 44, 18, 8,
        0, 67, 84, 75, 75, 84, 67, 0,
        -44, -16, 68, 30, 30, 68, -16, -44,
        -136, -51, -64, 7, 7, -64, -51, -136
    };

    const int eg_knight[64] = {
        -30, -33, -4, -1, -1, -4, -33, -30,
        -27, -5, 2, 14, 14, 2, -5, -27,
        -6, 5, 14, 29, 29, 14, 5, -6,
        -1, 15, 32, 36, 36, 32, 15, -1,
        -1, 21, 32, 37, 37, 32, 21, -1,
        -16, -4, 16, 19, 19, 16, -4, -16,
        -22, 0, -9, 11, 11, -9, 0, -22,
        -62, -34, -4, -13, -13, -4, -34, -62
    };

    const int mg_bishop[64] = {
        -32, -26, -14, -21, -21, -14, -26, -32,
        -2, 21, 13, 1, 1, 13, 21, -2,
        -1, 12, 16, 7, 7, 16, 12, -1,
        -6, 6, 4, 24, 24, 4, 6, -6,
        -8, 0, 22, 37, 37, 22, 0, -8,
        -14, 32, 41, 32, 32, 41, 32, -14,
        -42, 12, 15, 3, 3, 15, 12, -42,
        -23, 0, -67, -36, -36, -67, 0, -23
    };

    const int eg_bishop[64] = {
        -16, -3, -13, -2, -2, -13, -3, -16,
        -17, -12, -4, 6, 6, -4, -12, -17,
        -9, -1, 10, 15, 15, 10, -1, -9,
        -3, 3, 15, 16, 16, 15, 3, -3,
        4, 9, 14, 14, 14, 14, 9, 4,
        7, 0, 6, 2, 2, 6, 0, 7,
        -7, 0, 1, -3, -3, 1, 0, -7,
        -15, -15, -6, -3, -3, -6, -15, -15
    };

    const int mg_rook[64] = {
        -25, -31, -3, 5, 5, -3, -31, -25,
        -65, -18, -12, -13, -13, -12, -18, -65,
        -46, -22, -16, -15, -15, -16, -22, -46,
        -37, -18, -17, -4, -4, -17, -18, -37,
        -29, -17, 13, 17, 17, 13, -17, -29,
        -2, 32, 27, 18, 18, 27, 32, -2,
        27, 20, 54, 62, 62, 54, 20, 27,
        29, 28, 12, 48, 48, 12, 28, 29
    };

    const int eg_rook[64] = {
        -11, 4, -5, -7, -7, -5, 4, -11,
        -4, -9, -5, -4, -4, -5, -9, -4,
        -10, -4, -9, -5, -5, -9, -4, -10,
        -3, -1, 1, -1, -1, 1, -1, -3,
        5, 1, 7, 1, 1, 7, 1, 5,
        2, 1, 1, 3, 3, 1, 1, 2,
        5, 8, 5, 0, 0, 5, 8, 5,
        8, 7, 13, 11, 11, 13, 7, 8
    };

    const int mg_queen[64] = {
        -28, -26, -18, -2, -2, -18, -26, -28,
        -19, -7, 11, 5, 5, 11, -7, -19,
        -7, 6, -7, -6, -6, -7, 6, -7,
        -8, -14, -9, -9, -9, -9, -14, -8,
        -16, -17, -2, -12, -12, -2, -17, -16,
        20, 13, 29, 16, 16, 29, 13, 20,
        13, -8, 24, -10, -10, 24, -8, 13,
        7, 19, 34, 33, 33, 34, 19, 7
    };

    const int eg_queen[64] = {
        -45, -32, -35, -31, -31, -35, -32, -45,
        -35, -37, -34, -23, -23, -34, -37, -35,
        -13, -17, 8, -1, -1, 8, -17, -13,
        -11, 12, 18, 31, 31, 18, 12, -11,
        12, 32, 24, 43, 43, 24, 32, 12,
        -13, 5, 14, 40, 40, 14, 5, -13,
        -16, 17, 20, 41, 41, 20, 17, -16,
        -2, 8, 12, 19, 19, 12, 8, -2
    };

    const int mg_king[64] = {
        -15, 36, 12, -53, 5, -26, 22, 14,
        1, 7, -8, -64, -43, -16, 10, 9,
        -14, -14, -22, -46, -44, -30, -14, -27,
        -49, -1, -27, -39, -46, -44, -33, -51,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -9, 24, 2, -16, -20, 6, 22, -22,
        29, -1, -20, -7, -8, -4, -38, -29,
        -65, 23, 16, -15, -56, -34, 2, 13
    };

    const int eg_king[64] = {
        -49, -34, -16, -18, -18, -16, -34, -49,
        -22, -7, 5, 15, 15, 5, -7, -22,
        -14, 3, 13, 21, 21, 13, 3, -14,
        -15, 2, 21, 23, 23, 21, 2, -15,
        -2, 25, 28, 26, 26, 28, 25, -2,
        12, 31, 34, 18, 18, 34, 31, 12,
        0, 21, 27, 17, 17, 27, 21, 0,
        -45, -15, -1, -14, -14, -1, -15, -45
    };


    const int* mg_table[6] = {mg_pawn, mg_knight, mg_bishop, mg_rook, mg_queen, mg_king};
    const int* eg_table[6] = {eg_pawn, eg_knight, eg_bishop, eg_rook, eg_queen, eg_king};

    int get_sq(Color c, Square sq) {
        return (c == BLACK) ? (sq ^ 56) : sq;
    }

    inline int chebyshev(int sq1, int sq2) {
        int f1 = sq1 % 8, r1 = sq1 / 8;
        int f2 = sq2 % 8, r2 = sq2 / 8;
        return std::max(std::abs(f1 - f2), std::abs(r1 - r2));
    }

    U64 get_front_span(Color c, Square sq) {
        U64 file = FileA << (sq % 8);
        U64 adj = 0;
        if ((sq % 8) > 0) adj |= (file >> 1);
        if ((sq % 8) < 7) adj |= (file << 1);
        U64 mask = file | adj;
        int r = sq / 8;
        if (c == WHITE) {
            if (r >= 7) return 0ULL;
            U64 rank_mask = ~((1ULL << ((r + 1) * 8)) - 1);
            return mask & rank_mask;
        } else {
            if (r <= 0) return 0ULL;
            U64 rank_mask = (1ULL << (r * 8)) - 1;
            return mask & rank_mask;
        }
    }

    void build_pawn_entry(const Board& board, PawnEntry& e) {
        e.key = board.pawn_key;
        e.mg[WHITE] = e.mg[BLACK] = e.eg[WHITE] = e.eg[BLACK] = 0;
        e.passed[WHITE] = e.passed[BLACK] = 0;

        U64 pawns[2] = {board.pieces[W_PAWN], board.pieces[B_PAWN]};
        for (int c = WHITE; c <= BLACK; ++c) {
            Color color = static_cast<Color>(c);
            Color opp = (color == WHITE) ? BLACK : WHITE;
            U64 our_pawns = pawns[color];
            U64 opp_pawns = pawns[opp];

            U64 bb = our_pawns;
            while (bb) {
                int sq = pop_lsb(bb);
                int r = (color == WHITE) ? (sq / 8) : (7 - sq / 8);
                U64 sq_bb = 1ULL << sq;
                U64 file_mask = FileA << (sq % 8);
                U64 adj_files = 0;
                if ((sq % 8) > 0) adj_files |= (file_mask >> 1);
                if ((sq % 8) < 7) adj_files |= (file_mask << 1);

                bool is_isolated = (our_pawns & adj_files) == 0;
                if (is_isolated) {
                    e.mg[color] -= 7;
                    e.eg[color] -= 15;
                }
                if (our_pawns & file_mask & ~((1ULL << sq) | ((1ULL << sq) - 1))) {
                    e.mg[color] -= 4;
                    e.eg[color] -= 11;
                }

                // Connected / Phalanx / Protected pawns
                U64 rank_mask = Rank1 << ((sq / 8) * 8);
                bool phalanx = (our_pawns & adj_files & rank_mask) != 0;
                U64 pawn_supporters = (color == WHITE) ?
                    (((sq_bb >> 9) & ~FileH) | ((sq_bb >> 7) & ~FileA)) :
                    (((sq_bb << 7) & ~FileH) | ((sq_bb << 9) & ~FileA));
                bool protected_pawn = (our_pawns & pawn_supporters) != 0;
                if (phalanx) {
                    e.mg[color] += 2 + r * 2;
                    e.eg[color] += -2;
                }
                if (protected_pawn) {
                    e.mg[color] += 5 + r * 3;
                    e.eg[color] += 5 - r;
                }

                U64 front = get_front_span(color, static_cast<Square>(sq));
                bool has_front_ally = (our_pawns & file_mask & front) != 0;
                if ((opp_pawns & front) == 0 && !has_front_ally) {
                    set_bit(e.passed[color], static_cast<Square>(sq));
                } else if (!is_isolated && (opp_pawns & front) != 0) {
                    Square stop_sq = static_cast<Square>((color == WHITE) ? (sq + 8) : (sq - 8));
                    bool stop_attacked = (Bitboards::PawnAttacks[color][stop_sq] & opp_pawns) != 0;
                    U64 behind_or_equal = (color == WHITE) ?
                        ((sq / 8 >= 7) ? ~0ULL : ((1ULL << ((sq / 8 + 1) * 8)) - 1)) :
                        ((sq / 8 <= 0) ? ~0ULL : ~((1ULL << ((sq / 8) * 8)) - 1));
                    bool no_support = (our_pawns & adj_files & behind_or_equal) == 0;
                    if (stop_attacked && no_support) {
                        e.mg[color] -= 9;
                        e.eg[color] -= 15;
                    }
                }
            }
        }
    }

    inline const PawnEntry& probe_pawn_entry(const Board& board, PawnEntry* table) {
        if (!table) {
            static thread_local PawnEntry fallback_table[PAWN_TABLE_SIZE];
            table = fallback_table;
        }
        PawnEntry& e = table[board.pawn_key & PAWN_TABLE_MASK];
        if (e.key != board.pawn_key) build_pawn_entry(board, e);
        return e;
    }

    int evaluate(const Board& board, PawnEntry* pawn_table) {
        if (std::popcount(board.occ()) <= 4) {
            int num_pieces = popcount(board.pieces[W_KNIGHT]) + popcount(board.pieces[W_BISHOP]) + 
                             popcount(board.pieces[W_ROOK]) + popcount(board.pieces[W_QUEEN]) +
                             popcount(board.pieces[B_KNIGHT]) + popcount(board.pieces[B_BISHOP]) + 
                             popcount(board.pieces[B_ROOK]) + popcount(board.pieces[B_QUEEN]) +
                             popcount(board.pieces[W_PAWN]) + popcount(board.pieces[B_PAWN]);
            
            if (num_pieces == 0) return 0; // KvK
            if (num_pieces == 1 && (popcount(board.pieces[W_KNIGHT]) == 1 || popcount(board.pieces[B_KNIGHT]) == 1 || 
                                    popcount(board.pieces[W_BISHOP]) == 1 || popcount(board.pieces[B_BISHOP]) == 1)) {
                return 0; // KvKN or KvKB
            }
            if (num_pieces == 2 && popcount(board.pieces[W_PAWN]) == 0 && popcount(board.pieces[B_PAWN]) == 0) {
                if (popcount(board.pieces[W_KNIGHT]) == 2 && (board.colors[BLACK] & ~board.pieces[B_KING]) == 0) return 0;
                if (popcount(board.pieces[B_KNIGHT]) == 2 && (board.colors[WHITE] & ~board.pieces[W_KING]) == 0) return 0;
                // Same-colored KBvKB or KBBvK with no pawns is insufficient mating material
                if (popcount(board.pieces[W_BISHOP]) == 1 && popcount(board.pieces[B_BISHOP]) == 1) {
                    int wb = lsb(board.pieces[W_BISHOP]);
                    int bb = lsb(board.pieces[B_BISHOP]);
                    if (((wb / 8 + wb % 8) & 1) == ((bb / 8 + bb % 8) & 1)) return 0;
                }
                if (popcount(board.pieces[W_BISHOP]) == 2 && (board.colors[BLACK] & ~board.pieces[B_KING]) == 0) {
                    U64 bbs = board.pieces[W_BISHOP];
                    int b1 = pop_lsb(bbs), b2 = pop_lsb(bbs);
                    if (((b1 / 8 + b1 % 8) & 1) == ((b2 / 8 + b2 % 8) & 1)) return 0;
                }
                if (popcount(board.pieces[B_BISHOP]) == 2 && (board.colors[WHITE] & ~board.pieces[W_KING]) == 0) {
                    U64 bbs = board.pieces[B_BISHOP];
                    int b1 = pop_lsb(bbs), b2 = pop_lsb(bbs);
                    if (((b1 / 8 + b1 % 8) & 1) == ((b2 / 8 + b2 % 8) & 1)) return 0;
                }
            }
        }

        if (NNUE::is_enabled()) {
            board.ensure_accumulator();
            int nnue_eval = NNUE::evaluate(board, board.accum_history[board.state_ply]);

            int w_pawns = popcount(board.pieces[W_PAWN]);
            int b_pawns = popcount(board.pieces[B_PAWN]);
            int w_knights = popcount(board.pieces[W_KNIGHT]);
            int b_knights = popcount(board.pieces[B_KNIGHT]);
            int w_bishops = popcount(board.pieces[W_BISHOP]);
            int b_bishops = popcount(board.pieces[B_BISHOP]);
            int w_rooks = popcount(board.pieces[W_ROOK]);
            int b_rooks = popcount(board.pieces[B_ROOK]);
            int w_queens = popcount(board.pieces[W_QUEEN]);
            int b_queens = popcount(board.pieces[B_QUEEN]);

            bool has_majors = (w_rooks | b_rooks | w_queens | b_queens) != 0;

            // P2: Drawish minor-piece endgames without pawns or majors (e.g., K+minor vs K+minor)
            if (w_pawns == 0 && b_pawns == 0 && !has_majors) {
                int w_minors = w_knights + w_bishops;
                int b_minors = b_knights + b_bishops;
                if (w_minors <= 1 && b_minors <= 1) {
                    nnue_eval /= 8;
                }
            } else if (w_bishops == 1 && b_bishops == 1 && w_knights == 0 && b_knights == 0 && !has_majors) {
                // P2: Pure opposite-colored bishops endgame scaling
                int w_sq = lsb(board.pieces[W_BISHOP]);
                int b_sq = lsb(board.pieces[B_BISHOP]);
                bool w_dark = ((w_sq / 8 + w_sq % 8) & 1) == 0;
                bool b_dark = ((b_sq / 8 + b_sq % 8) & 1) == 0;
                if (w_dark != b_dark) {
                    int pawn_diff = std::abs(w_pawns - b_pawns);
                    int ocb_scale = 128 + 16 * std::min(8, pawn_diff);
                    nnue_eval = nnue_eval * ocb_scale / 256;
                }
            }

            // P3: Gentle non-pawn material (npm) scaling (0.833x at npm=0 to 1.000x at npm=62)
            int npm = std::min(62, 3 * (w_knights + b_knights + w_bishops + b_bishops)
                                 + 5 * (w_rooks + b_rooks)
                                 + 9 * (w_queens + b_queens));
            nnue_eval = nnue_eval * (310 + npm) / 372;

            // P3: Smooth 50-move rule scaling (1.000x for half_moves <= 10, tapering to 0.550x at 100)
            if (board.half_moves > 10) {
                nnue_eval = nnue_eval * (200 - (std::min(board.half_moves, 100) - 10)) / 200;
            }

            return nnue_eval;
        }

        int mg[2] = {board.mg_val[WHITE], board.mg_val[BLACK]};
        int eg[2] = {board.eg_val[WHITE], board.eg_val[BLACK]};
        int gamePhase = board.game_phase;

        int w_king_sq = lsb(board.pieces[W_KING]);
        int b_king_sq = lsb(board.pieces[B_KING]);

        const PawnEntry& pawn_entry = probe_pawn_entry(board, pawn_table);
        int pawn_mg[2] = {pawn_entry.mg[WHITE], pawn_entry.mg[BLACK]};
        int pawn_eg[2] = {pawn_entry.eg[WHITE], pawn_entry.eg[BLACK]};
        int mob_mg[2] = {0, 0}, mob_eg[2] = {0, 0};
        int ks_mg[2] = {0, 0}, ks_eg[2] = {0, 0};

        U64 pawns[2] = {board.pieces[W_PAWN], board.pieces[B_PAWN]};

        U64 enemy_pawn_attacks[2] = {0, 0};
        U64 wp = pawns[WHITE];
        while (wp) {
            enemy_pawn_attacks[WHITE] |= Bitboards::PawnAttacks[WHITE][pop_lsb(wp)];
        }
        U64 bp = pawns[BLACK];
        while (bp) {
            enemy_pawn_attacks[BLACK] |= Bitboards::PawnAttacks[BLACK][pop_lsb(bp)];
        }

        // Bishop pair bonus
        if (popcount(board.pieces[W_BISHOP]) >= 2) { mg[WHITE] += 35; eg[WHITE] += 50; }
        if (popcount(board.pieces[B_BISHOP]) >= 2) { mg[BLACK] += 35; eg[BLACK] += 50; }

        for (int c = WHITE; c <= BLACK; ++c) {
            Color color = static_cast<Color>(c);
            Color opp = (color == WHITE) ? BLACK : WHITE;
            
            U64 our_pawns = pawns[color];
            U64 opp_pawns = pawns[opp];

            for (int pt = PAWN; pt <= KING; ++pt) {
                Piece p = static_cast<Piece>((color == WHITE) ? pt : pt + 6);
                U64 bb = board.pieces[p];
                
                while (bb) {
                    int sq = pop_lsb(bb);

                    // --- Positional Evaluation ---
                    if (pt == PAWN) {
                        if (get_bit(pawn_entry.passed[color], static_cast<Square>(sq))) {
                            int r = (color == WHITE) ? (sq / 8) : 7 - (sq / 8);
                            
                            // Use reasonable arrays/multipliers instead of quadratic explosions
                            const int passed_bonus_mg[8] = {0, 2, 5, 15, 30, 45, 58, 0};
                            const int passed_bonus_eg[8] = {0, 4, 16, 40, 64, 85, 116, 0};
                            
                            int bonus_mg = passed_bonus_mg[r];
                            int bonus_eg = passed_bonus_eg[r];

                            // Check Blockade
                            Square forward_sq = static_cast<Square>((color == WHITE) ? sq + 8 : sq - 8);
                            if (board.piece_on(forward_sq) != EMPTY_PIECE) {
                                bonus_mg /= 2;
                                bonus_eg /= 2;
                            }

                            // 1. King-to-Passed-Pawn distance
                            int our_king = (color == WHITE) ? w_king_sq : b_king_sq;
                            int opp_king = (color == WHITE) ? b_king_sq : w_king_sq;
                            int our_dist = chebyshev(sq, our_king);
                            int opp_dist = chebyshev(sq, opp_king);

                            // Bonus for our king being close, penalty for enemy king being close
                            bonus_eg += (8 - our_dist) * 8;
                            bonus_eg -= (8 - opp_dist) * 12;
                            bonus_eg = std::max(0, bonus_eg);

                            // 2. Rule of the Square
                            int dist_to_prom = 7 - r;
                            if (r == 1) dist_to_prom--;
                            
                            int eff_dist_to_prom = dist_to_prom;
                            if (board.side_to_move != color) eff_dist_to_prom++;
                            
                            U64 opp_major_minor = board.occ(opp) & ~opp_pawns & ~board.pieces[(opp == WHITE) ? W_KING : B_KING];
                            U64 file_mask_p = FileA << (sq % 8);
                            U64 path_mask = (color == WHITE) ? (file_mask_p & ~((1ULL << ((sq / 8 + 1) * 8)) - 1))
                                                             : (file_mask_p & ((1ULL << ((sq / 8) * 8)) - 1));
                            bool path_clear = (board.occ(color) & path_mask) == 0;

                            Square prom_sq = static_cast<Square>((color == WHITE) ? (sq % 8 + 56) : (sq % 8));
                            int opp_dist_to_prom = chebyshev(prom_sq, opp_king);

                            if (opp_major_minor == 0 && path_clear && opp_dist_to_prom > eff_dist_to_prom) {
                                bonus_eg += 250; // Massive bonus
                            }

                            pawn_mg[color] += bonus_mg;
                            pawn_eg[color] += bonus_eg;
                        }
                    }

                    if (pt == ROOK) {
                        U64 file_mask = FileA << (sq % 8);
                        if ((our_pawns & file_mask) == 0) {
                            if ((opp_pawns & file_mask) == 0) {
                                // Open file
                                mob_mg[color] += 40;
                                mob_eg[color] += 14;
                            } else {
                                // Semi-open file
                                mob_mg[color] += 19;
                                mob_eg[color] += 18;
                            }
                        } else {
                            // Rook behind own passed pawn bonus
                            int p_sq = (color == WHITE) ? (63 - std::countl_zero(our_pawns & file_mask)) : std::countr_zero(our_pawns & file_mask);
                            U64 front = get_front_span(color, static_cast<Square>(p_sq));
                            if ((opp_pawns & front) == 0) {
                                if ((color == WHITE && sq < p_sq) || (color == BLACK && sq > p_sq)) {
                                    mob_eg[color] += 31;
                                }
                            }
                        }

                        // Tarrasch rule: Rook behind enemy passed pawn
                        U64 opp_passed_on_file = pawn_entry.passed[opp] & file_mask;
                        if (opp_passed_on_file) {
                            int ep_sq = lsb(opp_passed_on_file);
                            if ((color == WHITE && sq > ep_sq) || (color == BLACK && sq < ep_sq)) {
                                mob_eg[color] += 28;
                            }
                        }

                        // Rook on 7th/2nd rank, extra if enemy king still on back rank
                        // or enemy pawns are still stuck on that rank
                        bool on_seventh = (color == WHITE) ? (sq / 8 == 6) : (sq / 8 == 1);
                        if (on_seventh) {
                            int bonus_mg = 3, bonus_eg = 5;
                            int opp_king_sq = (color == WHITE) ? b_king_sq : w_king_sq;
                            int back_rank = (color == WHITE) ? 7 : 0;
                            U64 seventh_rank_mask = (color == WHITE) ? Rank7 : Rank2;
                            if ((opp_king_sq / 8 == back_rank) || (opp_pawns & seventh_rank_mask)) {
                                bonus_mg += 3;
                                bonus_eg += 4;
                            }
                            mob_mg[color] += bonus_mg;
                            mob_eg[color] += bonus_eg;
                        }
                    }

                    // Mobility & Outposts
                    if (pt == KNIGHT || pt == BISHOP || pt == ROOK || pt == QUEEN) {
                        U64 attacks = 0;
                        if (pt == KNIGHT) attacks = Bitboards::KnightAttacks[sq];
                        else if (pt == BISHOP) attacks = Magic::get_bishop_attacks(static_cast<Square>(sq), board.occ());
                        else if (pt == ROOK) attacks = Magic::get_rook_attacks(static_cast<Square>(sq), board.occ());
                        else if (pt == QUEEN) attacks = Magic::get_queen_attacks(static_cast<Square>(sq), board.occ());

                        U64 safe_moves = attacks & ~board.occ(color) & ~enemy_pawn_attacks[opp];
                        int mob = popcount(safe_moves);
                        mob_mg[color] += mob * MobilityWeightMG[pt];
                        mob_eg[color] += mob * MobilityWeightEG[pt];

                        // Outposts (Knights and Bishops on ranks 4,5,6 defended by pawn,
                        // and not challengeable by an enemy pawn on an adjacent file)
                        if (pt == KNIGHT || pt == BISHOP) {
                            int r = (color == WHITE) ? (sq / 8) : 7 - (sq / 8);
                            if (r >= 3 && r <= 5) { // rank 4, 5, 6
                                U64 pawn_defenders = (color == WHITE) ?
                                    (((1ULL << sq) >> 9) & ~FileH) | (((1ULL << sq) >> 7) & ~FileA) :
                                    (((1ULL << sq) << 7) & ~FileH) | (((1ULL << sq) << 9) & ~FileA);

                                U64 file_mask_here = FileA << (sq % 8);
                                U64 adjacent_front_span = get_front_span(color, static_cast<Square>(sq)) & ~file_mask_here;
                                bool can_be_challenged = (opp_pawns & adjacent_front_span) != 0;

                                if ((our_pawns & pawn_defenders) && !can_be_challenged) {
                                    mob_mg[color] += 29;
                                    mob_eg[color] += 15;
                                }
                            }
                        }
                    }

                    // King Safety (Pawn Shield, Pawn Storm, Open Files, Attackers)
                    if (pt == KING) {
                        bool has_castled = (color == WHITE) ? (sq == G1 || sq == C1 || sq == B1) : (sq == G8 || sq == C8 || sq == B8);
                        uint8_t c_mask = (color == WHITE) ? (WK | WQ) : (BK | BQ);
                        if (has_castled) {
                            mg[color] += 10;
                        } else if (board.castle_rights & c_mask) {
                            mg[color] += 10;
                        }
                        // Trapped rook penalty
                        if (color == WHITE) {
                            if ((sq == F1 || sq == G1) && (board.pieces[W_ROOK] & (1ULL << H1))) mg[color] -= 25;
                            if ((sq == C1 || sq == B1) && (board.pieces[W_ROOK] & (1ULL << A1))) mg[color] -= 25;
                        } else {
                            if ((sq == F8 || sq == G8) && (board.pieces[B_ROOK] & (1ULL << H8))) mg[color] -= 25;
                            if ((sq == C8 || sq == B8) && (board.pieces[B_ROOK] & (1ULL << A8))) mg[color] -= 25;
                        }

                        int r = (color == WHITE) ? (sq / 8) : 7 - (sq / 8);
                        int ks_penalty = 0;

                        if (r >= 3) {
                            ks_penalty += (r - 2) * 30; // Exposed king on 4th+ rank in middlegame
                        }

                        int kf = sq % 8;
                        int shelter_start = (kf <= 2) ? 0 : ((kf >= 5) ? 5 : (kf - 1));
                        U64 shelter_zone = (FileA << shelter_start) | (FileA << (shelter_start + 1)) | (FileA << (shelter_start + 2));

                        int wk_file = w_king_sq % 8;
                        int bk_file = b_king_sq % 8;
                        bool opposite_castling = (wk_file <= 3 && bk_file >= 5) || (wk_file >= 5 && bk_file <= 3);

                        int missing_shield = 0;
                        int open_shield_files = 0;

                        if (r <= 2) {
                            // Mask out pawns strictly behind the king rank
                            U64 ahead_mask = (color == WHITE) ? (~0ULL << (r * 8)) : (~0ULL >> (r * 8));

                            // Per-file pawn shield evaluation across the 3-file king shelter
                            for (int f = shelter_start; f <= shelter_start + 2; ++f) {
                                U64 f_mask = FileA << f;
                                U64 our_f_pawns = our_pawns & f_mask & ahead_mask;
                                bool is_king_file = (f == kf);

                                if (our_f_pawns) {
                                    int p_sq = (color == WHITE) ? lsb(our_f_pawns) : (63 - std::countl_zero(our_f_pawns));
                                    int pr = (color == WHITE) ? (p_sq / 8) : (7 - p_sq / 8);
                                    if (pr == 1) {
                                        // Intact shield pawn on home rank 2
                                    } else if (pr == 2) {
                                        ks_penalty += (r == 2) ? 6 : 2;
                                    } else if (pr == 3) {
                                        ks_penalty += is_king_file ? 16 : 10;
                                    } else {
                                        missing_shield++;
                                        ks_penalty += is_king_file ? 36 : 16;
                                        if ((opp_pawns & f_mask) == 0) {
                                            open_shield_files++;
                                            ks_penalty += is_king_file ? 8 : 5;
                                        }
                                    }
                                } else {
                                    missing_shield++;
                                    ks_penalty += is_king_file ? ((our_pawns & f_mask) ? 36 : 38) : 16;
                                    if ((opp_pawns & f_mask) == 0) {
                                        open_shield_files++;
                                        ks_penalty += is_king_file ? 8 : 5;
                                    }
                                }
                            }

                            // Enemy pawn storm toward our king shelter
                            int storm_penalty = 0;
                            U64 storm_pawns = opp_pawns & shelter_zone;
                            while (storm_pawns) {
                                int psq = pop_lsb(storm_pawns);
                                int pr = (opp == WHITE) ? (psq / 8) : (7 - psq / 8);
                                if (pr == 3) storm_penalty += 4;
                                else if (pr == 4) storm_penalty += 10;
                                else if (pr == 5) storm_penalty += 21;
                                else if (pr == 6) storm_penalty += 28;
                            }
                            if (opposite_castling) {
                                storm_penalty = (storm_penalty * 3) / 2;
                            }
                            ks_penalty += storm_penalty;
                        }

                        // Enemy rook/queen on semi-open or open files in king shelter
                        U64 enemy_heavy = board.pieces[(color == WHITE) ? B_ROOK : W_ROOK] | board.pieces[(color == WHITE) ? B_QUEEN : W_QUEEN];
                        int heavy_file_penalty = 0;
                        for (int f = shelter_start; f <= shelter_start + 2; ++f) {
                            U64 f_mask = FileA << f;
                            if ((our_pawns & f_mask) == 0 && (enemy_heavy & f_mask)) {
                                heavy_file_penalty += (f == kf) ? 44 : 15;
                            }
                        }
                        if (opposite_castling) {
                            heavy_file_penalty = (heavy_file_penalty * 5) / 4;
                        }
                        ks_penalty += heavy_file_penalty;

                        // King Danger from enemy pieces attacking king ring
                        U64 king_ring = Bitboards::KingAttacks[sq];
                        int attack_units = 0;
                        int num_attackers = 0;

                        U64 opp_knights = board.pieces[(color == WHITE) ? B_KNIGHT : W_KNIGHT];
                        while (opp_knights) {
                            int n_sq = pop_lsb(opp_knights);
                            if (Bitboards::KnightAttacks[n_sq] & king_ring) { attack_units += 2; num_attackers++; }
                        }
                        U64 opp_bishops = board.pieces[(color == WHITE) ? B_BISHOP : W_BISHOP];
                        while (opp_bishops) {
                            int b_sq = pop_lsb(opp_bishops);
                            if (Magic::get_bishop_attacks(static_cast<Square>(b_sq), board.occ()) & king_ring) { attack_units += 2; num_attackers++; }
                        }
                        U64 opp_rooks = board.pieces[(color == WHITE) ? B_ROOK : W_ROOK];
                        while (opp_rooks) {
                            int r_sq = pop_lsb(opp_rooks);
                            if (Magic::get_rook_attacks(static_cast<Square>(r_sq), board.occ()) & king_ring) { attack_units += 3; num_attackers++; }
                        }
                        U64 opp_queens = board.pieces[(color == WHITE) ? B_QUEEN : W_QUEEN];
                        bool has_opp_queen = (opp_queens != 0);
                        while (opp_queens) {
                            int q_sq = pop_lsb(opp_queens);
                            if (Magic::get_queen_attacks(static_cast<Square>(q_sq), board.occ()) & king_ring) { attack_units += 5; num_attackers++; }
                        }

                        if (num_attackers >= 1 && attack_units > 0) {
                            if (r <= 2 && (missing_shield >= 2 || open_shield_files >= 1)) {
                                attack_units += std::min(2, (missing_shield >= 2 ? 1 : 0) + open_shield_files);
                                if (opposite_castling && num_attackers >= 2) {
                                    attack_units += 1;
                                }
                            }
                            const int danger_table[15] = {0, 4, 10, 18, 30, 46, 66, 90, 118, 150, 186, 226, 270, 315, 360};
                            int danger = danger_table[std::min(14, attack_units)];
                            if (num_attackers == 1) danger /= 2;
                            if (!has_opp_queen) danger /= 2;
                            ks_penalty += (danger * 90) / 100;
                        }

                        ks_mg[color] -= std::min(ks_penalty, 300);
                    }
                }
            }

            // Pawn threats against enemy non-pawn pieces
            U64 opp_minors_majors = board.occ(opp) & ~opp_pawns & ~board.pieces[(opp == WHITE) ? W_KING : B_KING];
            U64 pawn_threats = enemy_pawn_attacks[color] & opp_minors_majors;
            if (pawn_threats) {
                int cnt = popcount(pawn_threats);
                mob_mg[color] += cnt * 31;
                mob_eg[color] += cnt * 22;
            }

            // Connected rooks: same rank/file with no blockers between them
            U64 our_rooks = board.pieces[(color == WHITE) ? W_ROOK : B_ROOK];
            U64 remaining_rooks = our_rooks;
            while (remaining_rooks) {
                int r1 = pop_lsb(remaining_rooks);
                if (Magic::get_rook_attacks(static_cast<Square>(r1), board.occ()) & remaining_rooks) {
                    mob_mg[color] += 7;
                    mob_eg[color] += 10;
                }
            }
        }

        mg[WHITE] += pawn_mg[WHITE] + mob_mg[WHITE] + ks_mg[WHITE];
        eg[WHITE] += pawn_eg[WHITE] + mob_eg[WHITE] + ks_eg[WHITE];
        mg[BLACK] += pawn_mg[BLACK] + mob_mg[BLACK] + ks_mg[BLACK];
        eg[BLACK] += pawn_eg[BLACK] + mob_eg[BLACK] + ks_eg[BLACK];

        // Smooth undevelopment penalty (tapered automatically via mgScore)
        if (board.piece_on(B1) == W_KNIGHT) { mg[WHITE] -= 6; }
        if (board.piece_on(G1) == W_KNIGHT) { mg[WHITE] -= 6; }
        if (board.piece_on(C1) == W_BISHOP) { mg[WHITE] -= 6; }
        if (board.piece_on(F1) == W_BISHOP) { mg[WHITE] -= 6; }

        if (board.piece_on(B8) == B_KNIGHT) { mg[BLACK] -= 6; }
        if (board.piece_on(G8) == B_KNIGHT) { mg[BLACK] -= 6; }
        if (board.piece_on(C8) == B_BISHOP) { mg[BLACK] -= 6; }
        if (board.piece_on(F8) == B_BISHOP) { mg[BLACK] -= 6; }

        int mgScore = mg[WHITE] - mg[BLACK];
        int egScore = eg[WHITE] - eg[BLACK];
        
        // 3. Endgame King Mating Net (Push to edge, or corner for KBNvK)
        bool b_bare_king = (board.occ(BLACK) == board.pieces[B_KING]);
        bool w_bare_king = (board.occ(WHITE) == board.pieces[W_KING]);
        if (egScore > 400 && (gamePhase <= 2 || b_bare_king)) {
            int opp_king_r = b_king_sq / 8;
            int opp_king_f = b_king_sq % 8;
            if (b_bare_king && popcount(board.pieces[W_BISHOP]) == 1 && popcount(board.pieces[W_KNIGHT]) == 1 &&
                popcount(board.pieces[W_ROOK]) == 0 && popcount(board.pieces[W_QUEEN]) == 0 && popcount(board.pieces[W_PAWN]) == 0) {
                int b_sq = lsb(board.pieces[W_BISHOP]);
                bool b_dark = ((b_sq / 8 + b_sq % 8) & 1) == 0;
                int c1_dist = chebyshev(b_king_sq, b_dark ? A1 : H1);
                int c2_dist = chebyshev(b_king_sq, b_dark ? H8 : A8);
                egScore += (7 - std::min(c1_dist, c2_dist)) * 20;
            } else {
                int edge_dist = std::min(opp_king_r, 7 - opp_king_r) + std::min(opp_king_f, 7 - opp_king_f);
                egScore += (7 - edge_dist) * 10;
            }
            egScore += (7 - chebyshev(w_king_sq, b_king_sq)) * 5;
        } else if (egScore < -400 && (gamePhase <= 2 || w_bare_king)) {
            int opp_king_r = w_king_sq / 8;
            int opp_king_f = w_king_sq % 8;
            if (w_bare_king && popcount(board.pieces[B_BISHOP]) == 1 && popcount(board.pieces[B_KNIGHT]) == 1 &&
                popcount(board.pieces[B_ROOK]) == 0 && popcount(board.pieces[B_QUEEN]) == 0 && popcount(board.pieces[B_PAWN]) == 0) {
                int b_sq = lsb(board.pieces[B_BISHOP]);
                bool b_dark = ((b_sq / 8 + b_sq % 8) & 1) == 0;
                int c1_dist = chebyshev(w_king_sq, b_dark ? A1 : H1);
                int c2_dist = chebyshev(w_king_sq, b_dark ? H8 : A8);
                egScore -= (7 - std::min(c1_dist, c2_dist)) * 20;
            } else {
                int edge_dist = std::min(opp_king_r, 7 - opp_king_r) + std::min(opp_king_f, 7 - opp_king_f);
                egScore -= (7 - edge_dist) * 10;
            }
            egScore -= (7 - chebyshev(b_king_sq, w_king_sq)) * 5;
        }

        // 4. Endgame Scaling (Drawish positions)
        if (egScore > 0 && popcount(board.pieces[W_PAWN]) == 0 &&
            popcount(board.pieces[W_ROOK]) == 0 && popcount(board.pieces[W_QUEEN]) == 0) {
            int wn = popcount(board.pieces[W_KNIGHT]);
            int wb = popcount(board.pieces[W_BISHOP]);
            if (wn + wb <= 1 || (wn == 2 && wb == 0)) {
                egScore /= 4;
            }
        } else if (egScore < 0 && popcount(board.pieces[B_PAWN]) == 0 &&
                   popcount(board.pieces[B_ROOK]) == 0 && popcount(board.pieces[B_QUEEN]) == 0) {
            int bn = popcount(board.pieces[B_KNIGHT]);
            int bb_cnt = popcount(board.pieces[B_BISHOP]);
            if (bn + bb_cnt <= 1 || (bn == 2 && bb_cnt == 0)) {
                egScore /= 4;
            }
        }

        if (popcount(board.pieces[W_PAWN]) == 0 && popcount(board.pieces[B_PAWN]) == 0 &&
            popcount(board.pieces[W_ROOK]) == 0 && popcount(board.pieces[B_ROOK]) == 0 &&
            popcount(board.pieces[W_QUEEN]) == 0 && popcount(board.pieces[B_QUEEN]) == 0) {
            int wm = popcount(board.pieces[W_KNIGHT]) + popcount(board.pieces[W_BISHOP]);
            int bm = popcount(board.pieces[B_KNIGHT]) + popcount(board.pieces[B_BISHOP]);
            if (wm == 1 && bm == 1) {
                egScore /= 8;
            }
        }
        
        // Opposite-colored bishops
        if (popcount(board.pieces[W_BISHOP]) == 1 && popcount(board.pieces[B_BISHOP]) == 1 &&
            popcount(board.pieces[W_KNIGHT]) == 0 && popcount(board.pieces[B_KNIGHT]) == 0 &&
            popcount(board.pieces[W_ROOK]) == 0 && popcount(board.pieces[B_ROOK]) == 0 &&
            popcount(board.pieces[W_QUEEN]) == 0 && popcount(board.pieces[B_QUEEN]) == 0) {
            int w_bishop_sq = lsb(board.pieces[W_BISHOP]);
            int b_bishop_sq = lsb(board.pieces[B_BISHOP]);
            bool w_dark = ((w_bishop_sq / 8 + w_bishop_sq % 8) % 2) == 0;
            bool b_dark = ((b_bishop_sq / 8 + b_bishop_sq % 8) % 2) == 0;
            if (w_dark != b_dark) {
                egScore /= 2;
            }
        }

        int mgPhase = gamePhase;
        if (mgPhase > 24) mgPhase = 24;
        int egPhase = 24 - mgPhase;

        int score = (mgScore * mgPhase + egScore * egPhase) / 24;
        int result = (board.side_to_move == WHITE) ? score : -score;

        // Tempo bonus: small reward for the side to move, tapered like everything else
        const int TEMPO_BONUS_MG = 25;
        const int TEMPO_BONUS_EG = 15;
        result += (TEMPO_BONUS_MG * mgPhase + TEMPO_BONUS_EG * egPhase) / 24;

        return result;
    }
}
