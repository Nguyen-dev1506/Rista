#include "board.h"
#include <bit>
#include "magic.h"
#include "eval.h" // for PieceValueMG/EG, mg_table/eg_table, get_sq -- see add_piece_value below
#include <iostream>
#include <sstream>

// Whether a pawn of `side` sitting on `pawns_bb` can actually capture en
// passant on `ep_sq` -- i.e. whether the ep Zobrist key should be part of
// the hash. Was hand-duplicated (compute_hash, and twice in make_move for
// the outgoing and incoming ep square) with the same cap_left/cap_right
// mask-and-shift; any future edge-case fix here had to be replicated
// correctly in all three spots or compute_hash() and the incremental
// make_move path would silently disagree on the hash.
static inline bool ep_is_capturable(Color side, U64 pawns_bb, Square ep_sq) {
    U64 cap_left  = (side == WHITE) ? ((pawns_bb << 7) & 0x7F7F7F7F7F7F7F7FULL) : ((pawns_bb >> 9) & 0x7F7F7F7F7F7F7F7FULL);
    U64 cap_right = (side == WHITE) ? ((pawns_bb << 9) & 0xFEFEFEFEFEFEFEFEULL) : ((pawns_bb >> 7) & 0xFEFEFEFEFEFEFEFEULL);
    return (cap_left | cap_right) & (1ULL << ep_sq);
}

Board::Board() {
    state_history.resize(1024);
    set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

// Incremental material+PST bookkeeping. Called at exactly the same points
// pieces[]/mailbox are mutated in make_move/set_fen; unmake_move restores
// mg_val/eg_val/game_phase wholesale from State instead of reversing these,
// the same pattern already used for hash_key/pawn_key.
void Board::add_piece_value(Piece p, Square sq) {
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    int map_sq = Eval::get_sq(c, sq);
    mg_val[c] += Eval::PieceValueMG[pt] + Eval::mg_table[pt][map_sq];
    eg_val[c] += Eval::PieceValueEG[pt] + Eval::eg_table[pt][map_sq];
    if (pt == KNIGHT || pt == BISHOP) game_phase += 1;
    else if (pt == ROOK) game_phase += 2;
    else if (pt == QUEEN) game_phase += 4;
}

void Board::remove_piece_value(Piece p, Square sq) {
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    int map_sq = Eval::get_sq(c, sq);
    mg_val[c] -= Eval::PieceValueMG[pt] + Eval::mg_table[pt][map_sq];
    eg_val[c] -= Eval::PieceValueEG[pt] + Eval::eg_table[pt][map_sq];
    if (pt == KNIGHT || pt == BISHOP) game_phase -= 1;
    else if (pt == ROOK) game_phase -= 2;
    else if (pt == QUEEN) game_phase -= 4;
}

void Board::compute_hash() {
    hash_key = 0;
    pawn_key = 0;
    for (int p = 0; p < 12; p++) {
        U64 bb = pieces[p];
        while (bb) {
            int sq = pop_lsb(bb);
            hash_key ^= Zobrist::piece_keys[p][sq];
            if (p == W_PAWN || p == B_PAWN) pawn_key ^= Zobrist::piece_keys[p][sq];
        }
    }
    if (side_to_move == BLACK) hash_key ^= Zobrist::side_key;
    if (en_passant != NO_SQ) {
        // Only include the en-passant key if a pawn of the side to move
        // can actually capture en passant (matches Book::compute_polyglot_hash).
        U64 ep_pawns = pieces[(side_to_move == WHITE) ? W_PAWN : B_PAWN];
        if (ep_is_capturable(side_to_move, ep_pawns, en_passant)) {
            hash_key ^= Zobrist::enpassant_keys[en_passant % 8];
        }
    }
    hash_key ^= Zobrist::castle_keys[castle_rights];
}

void Board::update_hash_piece(Piece p, Square sq) {
    hash_key ^= Zobrist::piece_keys[p][sq];
}

bool Board::set_fen(const std::string& fen) {
    const Board saved = *this;   // hoan nguyen neu FEN khong hop le
    for (int i = 0; i < 12; i++) pieces[i] = 0;
    colors[0] = colors[1] = colors[2] = 0;
    mailbox.fill(EMPTY_PIECE);
    en_passant = NO_SQ;
    castle_rights = 0;
    half_moves = 0;
    full_moves = 1;
    state_ply = 0;
    mg_val[WHITE] = mg_val[BLACK] = 0;
    eg_val[WHITE] = eg_val[BLACK] = 0;
    game_phase = 0;

    std::istringstream iss(fen);
    std::string board_part, side, castling, ep, half, full;
    iss >> board_part >> side >> castling >> ep >> half >> full;

    int r = 7, c = 0;
    for (char ch : board_part) {
        if (ch == '/') { r--; c = 0; }
        else if (isdigit(ch)) { c += ch - '0'; }
        else {
            if (r >= 0 && r <= 7 && c >= 0 && c <= 7) {
                Square sq = static_cast<Square>(r * 8 + c);
                Piece p = EMPTY_PIECE;
                switch (ch) {
                    case 'P': p = W_PAWN; break; case 'N': p = W_KNIGHT; break;
                    case 'B': p = W_BISHOP; break; case 'R': p = W_ROOK; break;
                    case 'Q': p = W_QUEEN; break; case 'K': p = W_KING; break;
                    case 'p': p = B_PAWN; break; case 'n': p = B_KNIGHT; break;
                    case 'b': p = B_BISHOP; break; case 'r': p = B_ROOK; break;
                    case 'q': p = B_QUEEN; break; case 'k': p = B_KING; break;
                }
                if (p != EMPTY_PIECE) {
                    set_bit(pieces[p], sq);
                    set_bit(colors[piece_color(p)], sq);
                    set_bit(colors[BOTH], sq);
                    mailbox[sq] = p;
                    add_piece_value(p, sq);
                }
            }
            c++;
        }
    }

    side_to_move = (side == "w") ? WHITE : BLACK;

    for (char ch : castling) {
        if (ch == 'K') castle_rights |= WK;
        if (ch == 'Q') castle_rights |= WQ;
        if (ch == 'k') castle_rights |= BK;
        if (ch == 'q') castle_rights |= BQ;
    }

    if (ep != "-" && ep.size() >= 2) {
        int f = ep[0] - 'a';
        int r_ep = ep[1] - '1';
        // Bounds-check like the piece-placement loop above does: an
        // out-of-range square here would later be used directly in
        // "1ULL << en_passant" (shift-amount UB once out of 0-63) and in
        // Zobrist/attack-table lookups, so malformed input (e.g. "z9") must
        // fall back to the already-set NO_SQ default rather than compute a
        // garbage square.
        if (f >= 0 && f <= 7 && r_ep >= 0 && r_ep <= 7) {
            en_passant = static_cast<Square>(r_ep * 8 + f);
        }
    }

    if (!half.empty()) {
        try {
            half_moves = std::stoi(half);
        } catch (const std::exception&) {
            half_moves = 0;
        }
    }
    if (!full.empty()) {
        try {
            full_moves = std::stoi(full);
        } catch (const std::exception&) {
            full_moves = 1;
        }
    }
    
    // Xac thuc: phai dung MOT Vua moi ben. Moi phan con lai cua engine gia
    // dinh dieu nay (is_in_check() lay lsb(pieces[KING]) khong kiem tra rong).
    if (std::popcount(pieces[W_KING]) != 1 || std::popcount(pieces[B_KING]) != 1) {
        *this = saved;
        return false;
    }

    compute_hash();
    NNUE::refresh_accumulator(*this, accum);
    return true;
}

bool Board::is_attacked(Square sq, Color attacker) const {
    if (attacker == WHITE) {
        if (Bitboards::PawnAttacks[BLACK][sq] & pieces[W_PAWN]) return true;
        if (Bitboards::KnightAttacks[sq] & pieces[W_KNIGHT]) return true;
        if (Bitboards::KingAttacks[sq] & pieces[W_KING]) return true;
        U64 b_att = Magic::get_bishop_attacks(sq, colors[BOTH]);
        if (b_att & (pieces[W_BISHOP] | pieces[W_QUEEN])) return true;
        U64 r_att = Magic::get_rook_attacks(sq, colors[BOTH]);
        if (r_att & (pieces[W_ROOK] | pieces[W_QUEEN])) return true;
    } else {
        if (Bitboards::PawnAttacks[WHITE][sq] & pieces[B_PAWN]) return true;
        if (Bitboards::KnightAttacks[sq] & pieces[B_KNIGHT]) return true;
        if (Bitboards::KingAttacks[sq] & pieces[B_KING]) return true;
        U64 b_att = Magic::get_bishop_attacks(sq, colors[BOTH]);
        if (b_att & (pieces[B_BISHOP] | pieces[B_QUEEN])) return true;
        U64 r_att = Magic::get_rook_attacks(sq, colors[BOTH]);
        if (r_att & (pieces[B_ROOK] | pieces[B_QUEEN])) return true;
    }
    return false;
}

bool Board::is_in_check(Color c) const {
    U64 king_bb = pieces[c == WHITE ? W_KING : B_KING];
    if (!king_bb) return false;
    return is_attacked(static_cast<Square>(lsb(king_bb)), c == WHITE ? BLACK : WHITE);
}

void Board::make_move(Move m) {
    // state_ply is a combined game-ply + search-ply counter (see board.h),
    // so it's unbounded in principle: a long game plus deep search can push
    // it past any fixed capacity. Used to clamp to the last slot instead of
    // growing, which silently aliased unrelated plies onto the same index --
    // corrupting hash_key/pawn_key/material AND the saved NNUE accumulator
    // snapshot on unmake_move, and was read with NO clamp at all from
    // search.cpp's is_draw() (real out-of-bounds vector access). Grow
    // instead: this only reallocates O(log n) times over the vector's
    // lifetime (doubling), so it doesn't cost anything on the hot path.
    if (state_ply >= (int)state_history.size()) {
        state_history.resize(state_history.size() * 2);
    }
    int hist_idx = state_ply;
    state_history[hist_idx] = {en_passant, castle_rights, half_moves, hash_key, pawn_key,
                                {mg_val[WHITE], mg_val[BLACK]}, {eg_val[WHITE], eg_val[BLACK]},
                                game_phase, EMPTY_PIECE, accum};
    
    Square from = m.from();
    Square to = m.to();
    uint16_t flags = m.flags();
    
    Piece p = piece_on(from);
    Piece captured = piece_on(to);
    Color us = side_to_move;
    Color them = (us == WHITE) ? BLACK : WHITE;

    Square w_ksq = static_cast<Square>(std::countr_zero(pieces[W_KING]));
    Square b_ksq = static_cast<Square>(std::countr_zero(pieces[B_KING]));
    bool king_moved = (piece_type(p) == KING);

    // Precompute (before any piece mutation) whether the existing en-passant
    // square could actually be captured by "us" -- matches the same
    // condition used when this key was originally added to the hash.
    bool old_ep_capturable = false;
    if (en_passant != NO_SQ) {
        U64 ep_pawns = pieces[(us == WHITE) ? W_PAWN : B_PAWN];
        old_ep_capturable = ep_is_capturable(us, ep_pawns, en_passant);
    }

    state_history[hist_idx].captured = captured;
    
    // Remove piece from source
    clear_bit(pieces[p], from);
    clear_bit(colors[us], from);
    clear_bit(colors[BOTH], from);
    update_hash_piece(p, from);
    if (piece_type(p) == PAWN) pawn_key ^= Zobrist::piece_keys[p][from];
    remove_piece_value(p, from);
    mailbox[from] = EMPTY_PIECE;
    if (!king_moved) NNUE::update_accumulator_piece(accum, w_ksq, b_ksq, from, p, false);

    // Handle capture
    if (captured != EMPTY_PIECE && flags != EP_CAPTURE) {
        clear_bit(pieces[captured], to);
        clear_bit(colors[them], to);
        clear_bit(colors[BOTH], to);
        update_hash_piece(captured, to);
        if (piece_type(captured) == PAWN) pawn_key ^= Zobrist::piece_keys[captured][to];
        remove_piece_value(captured, to);
        if (!king_moved) NNUE::update_accumulator_piece(accum, w_ksq, b_ksq, to, captured, false);
    }

    // En-passant capture
    if (flags == EP_CAPTURE) {
        Square cap_sq = (us == WHITE) ? static_cast<Square>(to - 8) : static_cast<Square>(to + 8);
        Piece cap_p = (us == WHITE) ? B_PAWN : W_PAWN;
        clear_bit(pieces[cap_p], cap_sq);
        clear_bit(colors[them], cap_sq);
        clear_bit(colors[BOTH], cap_sq);
        update_hash_piece(cap_p, cap_sq);
        pawn_key ^= Zobrist::piece_keys[cap_p][cap_sq]; // cap_p is always a pawn
        remove_piece_value(cap_p, cap_sq);
        mailbox[cap_sq] = EMPTY_PIECE;
        if (!king_moved) NNUE::update_accumulator_piece(accum, w_ksq, b_ksq, cap_sq, cap_p, false);
    }

    // Handle Promotion
    Piece place_piece = p;
    if (flags >= N_PROMO && flags <= Q_PROMO_CAP) {
        int promo_type = (flags & 3);
        place_piece = static_cast<Piece>((us == WHITE ? W_KNIGHT : B_KNIGHT) + promo_type);
    }

    // Place piece at destination (overwrites any regular-capture mailbox
    // entry at `to` too, so that case needs no separate mailbox clear above)
    set_bit(pieces[place_piece], to);
    set_bit(colors[us], to);
    set_bit(colors[BOTH], to);
    update_hash_piece(place_piece, to);
    if (piece_type(place_piece) == PAWN) pawn_key ^= Zobrist::piece_keys[place_piece][to];
    add_piece_value(place_piece, to);
    mailbox[to] = place_piece;
    if (!king_moved) NNUE::update_accumulator_piece(accum, w_ksq, b_ksq, to, place_piece, true);

    // Castling
    if (flags == KING_CASTLE) {
        Square r_from = (us == WHITE) ? H1 : H8;
        Square r_to = (us == WHITE) ? F1 : F8;
        Piece r = (us == WHITE) ? W_ROOK : B_ROOK;
        clear_bit(pieces[r], r_from); clear_bit(colors[us], r_from); clear_bit(colors[BOTH], r_from);
        set_bit(pieces[r], r_to); set_bit(colors[us], r_to); set_bit(colors[BOTH], r_to);
        update_hash_piece(r, r_from); update_hash_piece(r, r_to);
        remove_piece_value(r, r_from); add_piece_value(r, r_to);
        mailbox[r_from] = EMPTY_PIECE; mailbox[r_to] = r;
    } else if (flags == QUEEN_CASTLE) {
        Square r_from = (us == WHITE) ? A1 : A8;
        Square r_to = (us == WHITE) ? D1 : D8;
        Piece r = (us == WHITE) ? W_ROOK : B_ROOK;
        clear_bit(pieces[r], r_from); clear_bit(colors[us], r_from); clear_bit(colors[BOTH], r_from);
        set_bit(pieces[r], r_to); set_bit(colors[us], r_to); set_bit(colors[BOTH], r_to);
        update_hash_piece(r, r_from); update_hash_piece(r, r_to);
        remove_piece_value(r, r_from); add_piece_value(r, r_to);
        mailbox[r_from] = EMPTY_PIECE; mailbox[r_to] = r;
    }
    
    // Update hash for ep and castle
    if (en_passant != NO_SQ && old_ep_capturable) hash_key ^= Zobrist::enpassant_keys[en_passant % 8];
    hash_key ^= Zobrist::castle_keys[castle_rights];

    en_passant = NO_SQ;
    if (flags == DOUBLE_PAWN) {
        en_passant = (us == WHITE) ? static_cast<Square>(to - 8) : static_cast<Square>(to + 8);
        U64 new_ep_pawns = pieces[(them == WHITE) ? W_PAWN : B_PAWN];
        if (ep_is_capturable(them, new_ep_pawns, en_passant)) {
            hash_key ^= Zobrist::enpassant_keys[en_passant % 8];
        }
    }
    
    // Update castling rights
    const int castling_rights_update[64] = {
        13, 15, 15, 15, 12, 15, 15, 14,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15,
         7, 15, 15, 15,  3, 15, 15, 11
    };
    castle_rights &= castling_rights_update[from];
    castle_rights &= castling_rights_update[to];
    hash_key ^= Zobrist::castle_keys[castle_rights];
    
    hash_key ^= Zobrist::side_key;
    side_to_move = them;
    
    if (piece_type(p) == PAWN || captured != EMPTY_PIECE) half_moves = 0;
    else half_moves++;
    
    if (us == BLACK) full_moves++;
    state_ply++;

    if (king_moved) {
        NNUE::refresh_accumulator(*this, accum);
    }
}

void Board::unmake_move(Move m) {
    state_ply--;
    // No clamp needed: this index was necessarily grown for in make_move
    // when this same ply was pushed (see the growth check there).
    State state = state_history[state_ply];
    
    Square from = m.from();
    Square to = m.to();
    uint16_t flags = m.flags();
    
    Color them = side_to_move;
    Color us = (them == WHITE) ? BLACK : WHITE;
    
    Piece captured = state.captured;
    Piece p = piece_on(to); // It's currently at 'to'
    
    // Reverse Promotion
    if (flags >= N_PROMO && flags <= Q_PROMO_CAP) {
        clear_bit(pieces[p], to);
        p = (us == WHITE) ? W_PAWN : B_PAWN;
        set_bit(pieces[p], to); // temporary, will be moved
    }
    
    // Move piece back
    clear_bit(pieces[p], to);
    clear_bit(colors[us], to);
    clear_bit(colors[BOTH], to);

    set_bit(pieces[p], from);
    set_bit(colors[us], from);
    set_bit(colors[BOTH], from);
    mailbox[to] = EMPTY_PIECE;
    mailbox[from] = p;

    // Restore capture (overwrites the EMPTY_PIECE mailbox write above)
    if (captured != EMPTY_PIECE && flags != EP_CAPTURE) {
        set_bit(pieces[captured], to);
        set_bit(colors[them], to);
        set_bit(colors[BOTH], to);
        mailbox[to] = captured;
    }

    // Restore EP capture
    if (flags == EP_CAPTURE) {
        Square cap_sq = (us == WHITE) ? static_cast<Square>(to - 8) : static_cast<Square>(to + 8);
        Piece cap_p = (us == WHITE) ? B_PAWN : W_PAWN;
        set_bit(pieces[cap_p], cap_sq);
        set_bit(colors[them], cap_sq);
        set_bit(colors[BOTH], cap_sq);
        mailbox[cap_sq] = cap_p;
    }

    // Reverse Castling
    if (flags == KING_CASTLE) {
        Square r_from = (us == WHITE) ? H1 : H8;
        Square r_to = (us == WHITE) ? F1 : F8;
        Piece r = (us == WHITE) ? W_ROOK : B_ROOK;
        clear_bit(pieces[r], r_to); clear_bit(colors[us], r_to); clear_bit(colors[BOTH], r_to);
        set_bit(pieces[r], r_from); set_bit(colors[us], r_from); set_bit(colors[BOTH], r_from);
        mailbox[r_to] = EMPTY_PIECE; mailbox[r_from] = r;
    } else if (flags == QUEEN_CASTLE) {
        Square r_from = (us == WHITE) ? A1 : A8;
        Square r_to = (us == WHITE) ? D1 : D8;
        Piece r = (us == WHITE) ? W_ROOK : B_ROOK;
        clear_bit(pieces[r], r_to); clear_bit(colors[us], r_to); clear_bit(colors[BOTH], r_to);
        set_bit(pieces[r], r_from); set_bit(colors[us], r_from); set_bit(colors[BOTH], r_from);
        mailbox[r_to] = EMPTY_PIECE; mailbox[r_from] = r;
    }
    
    // Restore state
    en_passant = state.ep;
    castle_rights = state.castle;
    half_moves = state.half_moves;
    hash_key = state.hash;
    pawn_key = state.pawn_hash;
    mg_val[WHITE] = state.mg_val[WHITE]; mg_val[BLACK] = state.mg_val[BLACK];
    eg_val[WHITE] = state.eg_val[WHITE]; eg_val[BLACK] = state.eg_val[BLACK];
    game_phase = state.game_phase;
    accum = state.accum;

    side_to_move = us;
    if (us == BLACK) full_moves--;
}

void Board::print() const {
    std::cout << "\n";
    for (int r = 7; r >= 0; r--) {
        std::cout << r + 1 << "  ";
        for (int c = 0; c < 8; c++) {
            Square sq = static_cast<Square>(r * 8 + c);
            Piece p = piece_on(sq);
            char ch = '.';
            switch (p) {
                case W_PAWN: ch = 'P'; break; case W_KNIGHT: ch = 'N'; break;
                case W_BISHOP: ch = 'B'; break; case W_ROOK: ch = 'R'; break;
                case W_QUEEN: ch = 'Q'; break; case W_KING: ch = 'K'; break;
                case B_PAWN: ch = 'p'; break; case B_KNIGHT: ch = 'n'; break;
                case B_BISHOP: ch = 'b'; break; case B_ROOK: ch = 'r'; break;
                case B_QUEEN: ch = 'q'; break; case B_KING: ch = 'k'; break;
                default: break;
            }
            std::cout << ch << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\n   a b c d e f g h\n";
    std::cout << "Side: " << (side_to_move == WHITE ? "White" : "Black") << "\n";
}
