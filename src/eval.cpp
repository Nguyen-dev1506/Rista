#include "eval.h"
#include "bitboard.h"
#include "magic.h"
#include "nnue.h"
#include <algorithm>
#include <cmath>

namespace Eval {
    const int PieceValueMG[6] = { 82, 337, 365, 477, 1025, 20000 };
    const int PieceValueEG[6] = { 94, 281, 297, 512,  936, 20000 };

    // Per-piece-type mobility weights, indexed like PieceValueMG/EG
    // (PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING). Knights/bishops weigh more
    // per safe square since mobility matters more for minor piece value;
    // queens weigh least since they're already inherently mobile.
    const int MobilityWeightMG[6] = { 0, 4, 4, 2, 1, 0 };
    const int MobilityWeightEG[6] = { 0, 5, 5, 3, 2, 0 };

    const int mg_pawn[64] = {
        0, 0, 0, 0, 0, 0, 0, 0,
        -35, -1, -20, -23, -15, 24, 38, -22,
        -26, -4, -4, -10, 3, 3, 33, -12,
        -27, -2, -5, 12, 17, 6, 10, -25,
        -14, 13, 6, 21, 23, 12, 17, -23,
        -6, 7, 26, 31, 65, 56, 25, -20,
        98, 134, 61, 95, 68, 126, 34, -11,
        0, 0, 0, 0, 0, 0, 0, 0
    };

    const int eg_pawn[64] = {
        0, 0, 0, 0, 0, 0, 0, 0,
        13, 8, 8, 10, 13, 0, 2, -7,
        4, 7, -6, 1, 0, -5, -1, -8,
        13, 9, -3, -7, -7, -8, 3, -1,
        32, 24, 13, 5, -2, 4, 17, 17,
        94, 100, 85, 67, 56, 53, 82, 84,
        178, 173, 158, 134, 147, 132, 165, 187,
        0, 0, 0, 0, 0, 0, 0, 0
    };

    const int mg_knight[64] = {
        -105, -21, -58, -33, -17, -28, -19, -23,
        -41, -21, -10, -8, -9, -11, -43, -22,
        -23, -9, 12, 10, 19, 17, 28, -9,
        -13, 4, 16, 13, 28, 19, 21, -8,
        -9, 17, 19, 53, 37, 69, 18, 22,
        -47, 60, 37, 65, 84, 129, 73, 44,
        -73, -41, 72, 36, 23, 62, 7, -17,
        -167, -89, -34, -49, 61, -97, -15, -107
    };

    const int eg_knight[64] = {
        -29, -51, -23, -15, -22, -18, -50, -64,
        -42, -20, -10, -5, -2, -20, -23, -44,
        -23, -3, -1, 15, 10, -3, -20, -22,
        -18, -6, 16, 25, 16, 17, 4, -18,
        -17, 3, 22, 22, 22, 11, 8, -18,
        -24, -20, 10, 9, -1, -9, -19, -41,
        -25, -8, -25, -2, -9, -25, -24, -52,
        -58, -38, -13, -28, -31, -27, -63, -99
    };

    const int mg_bishop[64] = {
        -33, -3, -14, -21, -13, -12, -39, -21,
        4, 15, 16, 0, 7, 21, 33, 1,
        0, 15, 15, 15, 14, 27, 18, 10,
        -6, 13, 13, 26, 34, 12, 10, 4,
        -4, 5, 19, 50, 37, 37, 7, -2,
        -16, 37, 43, 40, 35, 50, 37, -2,
        -26, 16, -18, -13, 30, 59, 18, -47,
        -29, 4, -82, -37, -25, -42, 7, -8
    };

    const int eg_bishop[64] = {
        -23, -9, -23, -5, -9, -16, -5, -17,
        -14, -18, -7, -1, 4, -9, -15, -27,
        -12, -3, 8, 10, 13, 3, -7, -15,
        -6, 3, 13, 19, 7, 10, -3, -9,
        -3, 9, 12, 9, 14, 10, 3, 2,
        2, -8, 0, -1, -2, 6, 0, 4,
        -8, -4, 7, -12, -3, -13, -4, -14,
        -14, -21, -11, -8, -7, -9, -17, -24
    };

    const int mg_rook[64] = {
        -19, -13, 1, 17, 16, 7, -37, -26,
        -44, -16, -20, -9, -1, 11, -6, -71,
        -45, -25, -16, -17, 3, 0, -5, -33,
        -36, -26, -12, -1, 9, -7, 6, -23,
        -24, -11, 7, 26, 24, 35, -8, -20,
        -5, 19, 26, 36, 17, 45, 61, 16,
        27, 32, 58, 62, 80, 67, 26, 44,
        32, 42, 32, 51, 63, 9, 31, 43
    };

    const int eg_rook[64] = {
        -9, 2, 3, -1, -5, -13, 4, -20,
        -6, -6, 0, 2, -9, -9, -11, -3,
        -4, 0, -5, -1, -7, -12, -8, -16,
        3, 5, 8, 4, -5, -6, -8, -11,
        4, 3, 13, 1, 2, 1, -1, 2,
        7, 7, 7, 5, 4, -3, -5, -3,
        11, 13, 13, 11, -3, 3, 8, 3,
        13, 10, 18, 15, 12, 12, 8, 5
    };

    const int mg_queen[64] = {
        -1, -18, -9, 10, -15, -25, -31, -50,
        -35, -8, 11, 2, 8, 15, -3, 1,
        -14, 2, -11, -2, -5, 2, 14, 5,
        -9, -26, -9, -10, -2, -4, 3, -3,
        -27, -27, -16, -16, -1, 17, -2, 1,
        -13, -17, 7, 8, 29, 56, 47, 57,
        -24, -39, -5, 1, -16, 57, 28, 54,
        -28, 0, 29, 12, 59, 44, 43, 45
    };

    const int eg_queen[64] = {
        -33, -28, -22, -43, -5, -32, -20, -41,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -16, -27, 15, 6, 9, 17, 10, 5,
        -18, 28, 19, 47, 31, 34, 12, 11,
        3, 22, 24, 45, 57, 40, 57, 36,
        -20, 6, 9, 49, 47, 35, 19, 9,
        -17, 20, 32, 41, 58, 25, 30, 0,
        -9, 22, 22, 27, 27, 19, 10, 20
    };

    const int mg_king[64] = {
        -15, 36, 12, -54, 8, -28, 24, 14,
        1, 7, -8, -64, -43, -16, 9, 8,
        -14, -14, -22, -46, -44, -30, -15, -27,
        -49, -1, -27, -39, -46, -44, -33, -51,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -9, 24, 2, -16, -20, 6, 22, -22,
        29, -1, -20, -7, -8, -4, -38, -29,
        -65, 23, 16, -15, -56, -34, 2, 13
    };

    const int eg_king[64] = {
        -53, -34, -21, -11, -28, -14, -24, -43,
        -27, -11, 4, 13, 14, 4, -5, -17,
        -19, -3, 11, 21, 23, 16, 7, -9,
        -18, -4, 21, 24, 27, 23, 9, -11,
        -8, 22, 24, 27, 26, 33, 26, 3,
        10, 17, 23, 15, 20, 45, 44, 13,
        -12, 17, 14, 17, 17, 38, 23, 11,
        -74, -35, -18, -18, -11, 15, 4, -17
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
                    e.mg[color] -= 15;
                    e.eg[color] -= 25;
                }
                if (our_pawns & file_mask & ~((1ULL << sq) | ((1ULL << sq) - 1))) {
                    e.mg[color] -= 10;
                    e.eg[color] -= 15;
                }

                // Connected / Phalanx / Protected pawns
                U64 rank_mask = Rank1 << ((sq / 8) * 8);
                bool phalanx = (our_pawns & adj_files & rank_mask) != 0;
                U64 pawn_supporters = (color == WHITE) ?
                    (((sq_bb >> 9) & ~FileH) | ((sq_bb >> 7) & ~FileA)) :
                    (((sq_bb << 7) & ~FileH) | ((sq_bb << 9) & ~FileA));
                bool protected_pawn = (our_pawns & pawn_supporters) != 0;
                if (phalanx) {
                    e.mg[color] += 5 + r * 2;
                    e.eg[color] += 6 + r * 2;
                }
                if (protected_pawn) {
                    e.mg[color] += 6 + r * 2;
                    e.eg[color] += 8 + r * 2;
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
                        e.mg[color] -= 12;
                        e.eg[color] -= 20;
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
        if (NNUE::is_loaded()) {
            return NNUE::evaluate(board, board.accum);
        }

        int mg[2] = {board.mg_val[WHITE], board.mg_val[BLACK]};
        int eg[2] = {board.eg_val[WHITE], board.eg_val[BLACK]};
        int gamePhase = board.game_phase;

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
        // FIX: KNN vs K la HOA -- hai Ma khong the ep mate mot Vua tran.
        // Truoc day Rista cham the co nay +181cp, nen no se doi ve KNNvK va
        // tuong minh dang thang, roi hoa theo luat 50 nuoc. Do duoc bang bo
        // test "thieu luc mate".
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
        if (popcount(board.pieces[W_BISHOP]) >= 2) { mg[WHITE] += 40; eg[WHITE] += 50; }
        if (popcount(board.pieces[B_BISHOP]) >= 2) { mg[BLACK] += 40; eg[BLACK] += 50; }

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
                            const int passed_bonus_mg[8] = {0, 5, 10, 20, 30, 45, 60, 0};
                            const int passed_bonus_eg[8] = {0, 10, 20, 35, 55, 80, 120, 0};
                            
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
                            bonus_eg += (8 - our_dist) * 2;
                            bonus_eg -= (8 - opp_dist) * 5;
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
                                mob_mg[color] += 45;
                                mob_eg[color] += 25;
                            } else {
                                // Semi-open file
                                mob_mg[color] += 20;
                                mob_eg[color] += 10;
                            }
                        } else {
                            // Rook behind own passed pawn bonus
                            int p_sq = (color == WHITE) ? (63 - std::countl_zero(our_pawns & file_mask)) : std::countr_zero(our_pawns & file_mask);
                            U64 front = get_front_span(color, static_cast<Square>(p_sq));
                            if ((opp_pawns & front) == 0) {
                                if ((color == WHITE && sq < p_sq) || (color == BLACK && sq > p_sq)) {
                                    mob_eg[color] += 30;
                                }
                            }
                        }

                        // Tarrasch rule: Rook behind enemy passed pawn
                        U64 opp_passed_on_file = pawn_entry.passed[opp] & file_mask;
                        if (opp_passed_on_file) {
                            int ep_sq = lsb(opp_passed_on_file);
                            if ((color == WHITE && sq > ep_sq) || (color == BLACK && sq < ep_sq)) {
                                mob_eg[color] += 25;
                            }
                        }

                        // Rook on 7th/2nd rank, extra if enemy king still on back rank
                        // or enemy pawns are still stuck on that rank
                        bool on_seventh = (color == WHITE) ? (sq / 8 == 6) : (sq / 8 == 1);
                        if (on_seventh) {
                            int bonus_mg = 10, bonus_eg = 15;
                            int opp_king_sq = (color == WHITE) ? b_king_sq : w_king_sq;
                            int back_rank = (color == WHITE) ? 7 : 0;
                            U64 seventh_rank_mask = (color == WHITE) ? Rank7 : Rank2;
                            if ((opp_king_sq / 8 == back_rank) || (opp_pawns & seventh_rank_mask)) {
                                bonus_mg += 8;
                                bonus_eg += 10;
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
                                    mob_mg[color] += 30;
                                    mob_eg[color] += 20;
                                }
                            }
                        }
                    }

                    // King Safety (Pawn Shield, Pawn Storm, Open Files, Attackers)
                    if (pt == KING) {
                        bool has_castled = (color == WHITE) ? (sq == G1 || sq == C1 || sq == B1) : (sq == G8 || sq == C8 || sq == B8);
                        uint8_t c_mask = (color == WHITE) ? (WK | WQ) : (BK | BQ);
                        if (has_castled) {
                            mg[color] += 15;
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
                            ks_penalty += (r - 2) * 35; // Exposed king on 4th+ rank in middlegame
                        }

                        U64 file_mask = FileA << (sq % 8);
                        U64 adj_files = 0;
                        if ((sq % 8) > 0) adj_files |= (file_mask >> 1);
                        if ((sq % 8) < 7) adj_files |= (file_mask << 1);
                        U64 zone_files = file_mask | adj_files;

                        // Shield ranks: 1 and 2 ranks directly ahead of the king
                        int king_rank = sq / 8;
                        U64 shield_ranks = 0;
                        if (color == WHITE) {
                            if (king_rank + 1 <= 7) shield_ranks |= (Rank1 << ((king_rank + 1) * 8));
                            if (king_rank + 2 <= 7) shield_ranks |= (Rank1 << ((king_rank + 2) * 8));
                        } else {
                            if (king_rank - 1 >= 0) shield_ranks |= (Rank1 << ((king_rank - 1) * 8));
                            if (king_rank - 2 >= 0) shield_ranks |= (Rank1 << ((king_rank - 2) * 8));
                        }

                        if (r <= 2) {
                            if ((our_pawns & file_mask) == 0) {
                                ks_penalty += 55;
                            } else {
                                int shield_count = std::min(3, popcount(our_pawns & zone_files & shield_ranks));
                                const int shield_penalties[4] = { 35, 18, 5, 0 };
                                ks_penalty += shield_penalties[shield_count];
                            }

                            if ((sq % 8) > 0 && (our_pawns & (file_mask >> 1)) == 0) ks_penalty += 25;
                            if ((sq % 8) < 7 && (our_pawns & (file_mask << 1)) == 0) ks_penalty += 25;

                            // Enemy pawn storm toward our king zone
                            U64 storm_pawns = opp_pawns & zone_files;
                            while (storm_pawns) {
                                int psq = pop_lsb(storm_pawns);
                                int pr = (opp == WHITE) ? (psq / 8) : (7 - psq / 8);
                                if (pr == 3) ks_penalty += 6;
                                else if (pr == 4) ks_penalty += 14;
                                else if (pr == 5) ks_penalty += 25;
                            }
                        }

                        // Enemy rook/queen on semi-open or open files near king
                        U64 enemy_heavy = board.pieces[(color == WHITE) ? B_ROOK : W_ROOK] | board.pieces[(color == WHITE) ? B_QUEEN : W_QUEEN];
                        if ((our_pawns & file_mask) == 0 && (enemy_heavy & file_mask)) ks_penalty += 45;
                        if ((sq % 8) > 0 && (our_pawns & (file_mask >> 1)) == 0 && (enemy_heavy & (file_mask >> 1))) ks_penalty += 25;
                        if ((sq % 8) < 7 && (our_pawns & (file_mask << 1)) == 0 && (enemy_heavy & (file_mask << 1))) ks_penalty += 25;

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
                            const int danger_table[15] = {0, 4, 10, 18, 30, 46, 66, 90, 118, 150, 186, 226, 270, 315, 360};
                            int danger = danger_table[std::min(14, attack_units)];
                            if (num_attackers == 1) danger /= 2;
                            if (!has_opp_queen) danger /= 2;
                            ks_penalty += danger;
                        }

                        ks_mg[color] -= std::min(ks_penalty, 280);
                    }
                }
            }

            // Pawn threats against enemy non-pawn pieces
            U64 opp_minors_majors = board.occ(opp) & ~opp_pawns & ~board.pieces[(opp == WHITE) ? W_KING : B_KING];
            U64 pawn_threats = enemy_pawn_attacks[color] & opp_minors_majors;
            if (pawn_threats) {
                int cnt = popcount(pawn_threats);
                mob_mg[color] += cnt * 18;
                mob_eg[color] += cnt * 14;
            }

            // Connected rooks: same rank/file with no blockers between them
            U64 our_rooks = board.pieces[(color == WHITE) ? W_ROOK : B_ROOK];
            U64 remaining_rooks = our_rooks;
            while (remaining_rooks) {
                int r1 = pop_lsb(remaining_rooks);
                if (Magic::get_rook_attacks(static_cast<Square>(r1), board.occ()) & remaining_rooks) {
                    mob_mg[color] += 8;
                    mob_eg[color] += 8;
                }
            }
        }

        mg[WHITE] += pawn_mg[WHITE] + mob_mg[WHITE] + ks_mg[WHITE];
        eg[WHITE] += pawn_eg[WHITE] + mob_eg[WHITE] + ks_eg[WHITE];
        mg[BLACK] += pawn_mg[BLACK] + mob_mg[BLACK] + ks_mg[BLACK];
        eg[BLACK] += pawn_eg[BLACK] + mob_eg[BLACK] + ks_eg[BLACK];

        // Smooth undevelopment penalty (tapered automatically via mgScore)
        if (board.piece_on(B1) == W_KNIGHT) { mg[WHITE] -= 15; }
        if (board.piece_on(G1) == W_KNIGHT) { mg[WHITE] -= 15; }
        if (board.piece_on(C1) == W_BISHOP) { mg[WHITE] -= 15; }
        if (board.piece_on(F1) == W_BISHOP) { mg[WHITE] -= 15; }

        if (board.piece_on(B8) == B_KNIGHT) { mg[BLACK] -= 15; }
        if (board.piece_on(G8) == B_KNIGHT) { mg[BLACK] -= 15; }
        if (board.piece_on(C8) == B_BISHOP) { mg[BLACK] -= 15; }
        if (board.piece_on(F8) == B_BISHOP) { mg[BLACK] -= 15; }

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
        const int TEMPO_BONUS_MG = 16;
        const int TEMPO_BONUS_EG = 4;
        result += (TEMPO_BONUS_MG * mgPhase + TEMPO_BONUS_EG * egPhase) / 24;

        return result;
    }
}
