#include "movegen.h"
#include "magic.h"

namespace MoveGen {
    void generate_pawn_moves(const Board& board, MoveList& list, Color us, bool gen_captures, bool gen_quiets, U64 target_mask = ~0ULL, bool allow_ep = true) {
        U64 pawns = board.pieces[us == WHITE ? W_PAWN : B_PAWN];
        U64 empty = ~board.occ();
        U64 enemies = board.occ(us == WHITE ? BLACK : WHITE);
        
        // Single push
        U64 push1 = (us == WHITE) ? ((pawns << 8) & empty) : ((pawns >> 8) & empty);
        
        U64 promo_mask = (us == WHITE) ? 0xFF00000000000000ULL : 0x00000000000000FFULL;
        U64 push1_promo = push1 & promo_mask & target_mask;
        U64 push1_quiet = push1 & ~promo_mask & target_mask;
        
        while (push1_promo) {
            int to = pop_lsb(push1_promo);
            int from = (us == WHITE) ? to - 8 : to + 8;
            if (gen_captures) {
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), Q_PROMO));
            }
            if (gen_quiets) {
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), R_PROMO));
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), B_PROMO));
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), N_PROMO));
            }
        }
        
        if (gen_quiets) {
            // Double push
            U64 rank3 = (us == WHITE) ? 0x0000000000FF0000ULL : 0;
            U64 rank6 = (us == BLACK) ? 0x0000FF0000000000ULL : 0;
            U64 push2 = (us == WHITE) ? (((push1 & rank3) << 8) & empty) : (((push1 & rank6) >> 8) & empty);
            push2 &= target_mask;
            
            U64 p1 = push1_quiet, p2 = push2;
            while (p1) {
                int to = pop_lsb(p1);
                int from = (us == WHITE) ? to - 8 : to + 8;
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), QUIET));
            }
            while (p2) {
                int to = pop_lsb(p2);
                int from = (us == WHITE) ? to - 16 : to + 16;
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), DOUBLE_PAWN));
            }
        }
        
        if (!gen_captures) return;

        // Captures
        U64 cap_left = (us == WHITE) ? ((pawns << 7) & 0x7F7F7F7F7F7F7F7FULL) : ((pawns >> 9) & 0x7F7F7F7F7F7F7F7FULL);
        U64 cap_right = (us == WHITE) ? ((pawns << 9) & 0xFEFEFEFEFEFEFEFEULL) : ((pawns >> 7) & 0xFEFEFEFEFEFEFEFEULL);
        
        U64 cap_l = cap_left & enemies & target_mask;
        U64 cap_r = cap_right & enemies & target_mask;
        
        while (cap_l) {
            int to = pop_lsb(cap_l);
            int from = (us == WHITE) ? to - 7 : to + 9;
            if ((us == WHITE && to >= A8) || (us == BLACK && to <= H1)) {
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), Q_PROMO_CAP));
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), R_PROMO_CAP));
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), B_PROMO_CAP));
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), N_PROMO_CAP));
            } else {
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), CAPTURE));
            }
        }
        
        while (cap_r) {
            int to = pop_lsb(cap_r);
            int from = (us == WHITE) ? to - 9 : to + 7;
            if ((us == WHITE && to >= A8) || (us == BLACK && to <= H1)) {
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), Q_PROMO_CAP));
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), R_PROMO_CAP));
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), B_PROMO_CAP));
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), N_PROMO_CAP));
            } else {
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), CAPTURE));
            }
        }
        
        // En Passant
        if (allow_ep && board.en_passant != NO_SQ) {
            U64 ep = (1ULL << board.en_passant);
            U64 ep_l = cap_left & ep;
            U64 ep_r = cap_right & ep;
            while (ep_l) {
                int to = pop_lsb(ep_l);
                int from = (us == WHITE) ? to - 7 : to + 9;
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), EP_CAPTURE));
            }
            while (ep_r) {
                int to = pop_lsb(ep_r);
                int from = (us == WHITE) ? to - 9 : to + 7;
                list.add(Move(static_cast<Square>(from), static_cast<Square>(to), EP_CAPTURE));
            }
        }
    }

    template <PieceType PT>
    void generate_piece_moves(const Board& board, MoveList& list, Color us, bool gen_captures, bool gen_quiets, U64 target_mask = ~0ULL) {
        Piece p = static_cast<Piece>((us == WHITE ? 0 : 6) + PT);
        U64 pieces = board.pieces[p];
        U64 enemies = board.occ(us == WHITE ? BLACK : WHITE) & target_mask;
        U64 empty = ~board.occ() & target_mask;
        
        while (pieces) {
            int from = pop_lsb(pieces);
            U64 attacks = 0;
            if constexpr (PT == KNIGHT) attacks = Bitboards::KnightAttacks[from];
            else if constexpr (PT == BISHOP) attacks = Magic::get_bishop_attacks(static_cast<Square>(from), board.occ());
            else if constexpr (PT == ROOK) attacks = Magic::get_rook_attacks(static_cast<Square>(from), board.occ());
            else if constexpr (PT == QUEEN) attacks = Magic::get_queen_attacks(static_cast<Square>(from), board.occ());
            else if constexpr (PT == KING) attacks = Bitboards::KingAttacks[from];
            
            if (gen_captures) {
                U64 caps = attacks & enemies;
                while (caps) {
                    int to = pop_lsb(caps);
                    list.add(Move(static_cast<Square>(from), static_cast<Square>(to), CAPTURE));
                }
            }
            if (gen_quiets) {
                U64 quiets = attacks & empty;
                while (quiets) {
                    int to = pop_lsb(quiets);
                    list.add(Move(static_cast<Square>(from), static_cast<Square>(to), QUIET));
                }
            }
        }
    }

    static void generate_pseudo_legal_impl(const Board& board, MoveList& list, bool gen_captures, bool gen_quiets) {
        Color us = board.side_to_move;
        
        generate_pawn_moves(board, list, us, gen_captures, gen_quiets);
        
        generate_piece_moves<KNIGHT>(board, list, us, gen_captures, gen_quiets);
        generate_piece_moves<BISHOP>(board, list, us, gen_captures, gen_quiets);
        generate_piece_moves<ROOK>(board, list, us, gen_captures, gen_quiets);
        generate_piece_moves<QUEEN>(board, list, us, gen_captures, gen_quiets);
        generate_piece_moves<KING>(board, list, us, gen_captures, gen_quiets);
        
        if (gen_quiets && board.castle_rights != 0) {
            // Castling
            if (us == WHITE && (board.castle_rights & (WK | WQ)) && board.piece_on(E1) == W_KING && !board.is_in_check(WHITE)) {
                if ((board.castle_rights & WK) && board.piece_on(H1) == W_ROOK) {
                    if (!get_bit(board.occ(), F1) && !get_bit(board.occ(), G1)) {
                        if (!board.is_attacked(F1, BLACK) && !board.is_attacked(G1, BLACK)) {
                            list.add(Move(E1, G1, KING_CASTLE));
                        }
                    }
                }
                if ((board.castle_rights & WQ) && board.piece_on(A1) == W_ROOK) {
                    if (!get_bit(board.occ(), D1) && !get_bit(board.occ(), C1) && !get_bit(board.occ(), B1)) {
                        if (!board.is_attacked(D1, BLACK) && !board.is_attacked(C1, BLACK)) {
                            list.add(Move(E1, C1, QUEEN_CASTLE));
                        }
                    }
                }
            } else if (us == BLACK && (board.castle_rights & (BK | BQ)) && board.piece_on(E8) == B_KING && !board.is_in_check(BLACK)) {
                if ((board.castle_rights & BK) && board.piece_on(H8) == B_ROOK) {
                    if (!get_bit(board.occ(), F8) && !get_bit(board.occ(), G8)) {
                        if (!board.is_attacked(F8, WHITE) && !board.is_attacked(G8, WHITE)) {
                            list.add(Move(E8, G8, KING_CASTLE));
                        }
                    }
                }
                if ((board.castle_rights & BQ) && board.piece_on(A8) == B_ROOK) {
                    if (!get_bit(board.occ(), D8) && !get_bit(board.occ(), C8) && !get_bit(board.occ(), B8)) {
                        if (!board.is_attacked(D8, WHITE) && !board.is_attacked(C8, WHITE)) {
                            list.add(Move(E8, C8, QUEEN_CASTLE));
                        }
                    }
                }
            }
        }
    }

    void generate_pseudo_legal(const Board& board, MoveList& list, bool captures_only) {
        generate_pseudo_legal_impl(board, list, true, !captures_only);
    }

    void generate_quiets(const Board& board, MoveList& list) {
        generate_pseudo_legal_impl(board, list, false, true);
    }

    static void generate_evasions_impl(const Board& board, MoveList& list, bool gen_captures, bool gen_quiets) {
        Color us = board.side_to_move;
        Color them = (us == WHITE) ? BLACK : WHITE;
        U64 king_bb = board.pieces[us == WHITE ? W_KING : B_KING];
        if (!king_bb) return;
        Square ksq = static_cast<Square>(std::countr_zero(king_bb));

        U64 occ = board.occ();
        U64 checkers = (Bitboards::PawnAttacks[us][ksq] & board.pieces[them == WHITE ? W_PAWN : B_PAWN])
                     | (Bitboards::KnightAttacks[ksq] & board.pieces[them == WHITE ? W_KNIGHT : B_KNIGHT])
                     | (Magic::get_bishop_attacks(ksq, occ) & (board.pieces[them == WHITE ? W_BISHOP : B_BISHOP] | board.pieces[them == WHITE ? W_QUEEN : B_QUEEN]))
                     | (Magic::get_rook_attacks(ksq, occ) & (board.pieces[them == WHITE ? W_ROOK : B_ROOK] | board.pieces[them == WHITE ? W_QUEEN : B_QUEEN]));

        if (checkers == 0) {
            generate_pseudo_legal_impl(board, list, gen_captures, gen_quiets);
            return;
        }

        // King evasions (always generated)
        generate_piece_moves<KING>(board, list, us, gen_captures, gen_quiets);

        // Double check: only king moves can evade
        if (std::popcount(checkers) > 1) {
            return;
        }

        Square checker_sq = static_cast<Square>(std::countr_zero(checkers));
        U64 target_mask = checkers;
        if (gen_quiets) {
            U64 between = 0;
            if (Magic::get_bishop_attacks(ksq, 0) & checkers) {
                between = Magic::get_bishop_attacks(ksq, checkers) & Magic::get_bishop_attacks(checker_sq, king_bb);
            } else if (Magic::get_rook_attacks(ksq, 0) & checkers) {
                between = Magic::get_rook_attacks(ksq, checkers) & Magic::get_rook_attacks(checker_sq, king_bb);
            }
            target_mask |= between;
        }

        bool allow_ep = false;
        if (gen_captures && board.en_passant != NO_SQ) {
            Square ep_victim_sq = static_cast<Square>(us == WHITE ? board.en_passant - 8 : board.en_passant + 8);
            if (checker_sq == ep_victim_sq || ((1ULL << board.en_passant) & target_mask)) {
                allow_ep = true;
            }
        }

        generate_pawn_moves(board, list, us, gen_captures, gen_quiets, target_mask, allow_ep);
        generate_piece_moves<KNIGHT>(board, list, us, gen_captures, gen_quiets, target_mask);
        generate_piece_moves<BISHOP>(board, list, us, gen_captures, gen_quiets, target_mask);
        generate_piece_moves<ROOK>(board, list, us, gen_captures, gen_quiets, target_mask);
        generate_piece_moves<QUEEN>(board, list, us, gen_captures, gen_quiets, target_mask);
    }

    void generate_evasions(const Board& board, MoveList& list, bool captures_only) {
        generate_evasions_impl(board, list, true, !captures_only);
    }

    void generate_evasions_quiets(const Board& board, MoveList& list) {
        generate_evasions_impl(board, list, false, true);
    }
}
