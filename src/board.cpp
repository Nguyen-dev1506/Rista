#include "board.h"
#include <algorithm>
#include <bit>
#include <cstring>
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
    accum_history.resize(1024);
    accum_idx.resize(1024);
    accum_gen.resize(1024);
    dirty_history.resize(1024);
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

void Board::recompute_hce() {
    mg_val[WHITE] = mg_val[BLACK] = 0;
    eg_val[WHITE] = eg_val[BLACK] = 0;
    game_phase = 0;
    for (int p = 0; p < 12; p++) {
        U64 bb = pieces[p];
        while (bb) {
            int sq = pop_lsb(bb);
            add_piece_value(static_cast<Piece>(p), static_cast<Square>(sq));
        }
    }
}

void Board::compute_hash() {
    hash_key = 0;
    pawn_key = 0;
    non_pawn_key[WHITE] = 0;
    non_pawn_key[BLACK] = 0;
    minor_key = 0;
    for (int p = 0; p < 12; p++) {
        U64 bb = pieces[p];
        Piece pc = static_cast<Piece>(p);
        PieceType pt = piece_type(pc);
        bool is_mk = (pt == KNIGHT || pt == BISHOP || pt == KING);
        while (bb) {
            int sq = pop_lsb(bb);
            U64 k = Zobrist::piece_keys[p][sq];
            hash_key ^= k;
            if (p == W_PAWN || p == B_PAWN) {
                pawn_key ^= k;
            } else {
                non_pawn_key[piece_color(pc)] ^= k;
                if (is_mk) minor_key ^= k;
            }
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
    std::istringstream iss(fen);
    std::string board_part, side, castling, ep, half, full;
    if (!(iss >> board_part >> side >> castling >> ep)) {
        return false;
    }
    iss >> half >> full;

    if (side != "w" && side != "b") return false;
    Color new_side = (side == "w") ? WHITE : BLACK;

    std::array<U64, 12> new_pieces{};
    U64 new_colors[3] = {0, 0, 0};
    std::array<Piece, 64> new_mailbox;
    new_mailbox.fill(EMPTY_PIECE);
    int new_mg[2] = {0, 0};
    int new_eg[2] = {0, 0};
    int new_phase = 0;
    int new_npm = 0;
    uint8_t new_pawn_cnt[2] = {0, 0};
    uint8_t new_minor_cnt[2] = {0, 0};
    uint8_t new_bishop_cnt[2] = {0, 0};
    uint8_t new_major_cnt[2] = {0, 0};
    uint8_t new_total_pieces = 0;

    int r = 7, c = 0;
    for (char ch : board_part) {
        if (ch == '/') {
            if (c != 8) return false;
            r--; c = 0;
        } else if (ch >= '1' && ch <= '8') {
            c += ch - '0';
        } else {
            if (r < 0 || r > 7 || c < 0 || c > 7) return false;
            Square sq = static_cast<Square>(r * 8 + c);
            Piece p = EMPTY_PIECE;
            switch (ch) {
                case 'P': p = W_PAWN; break; case 'N': p = W_KNIGHT; break;
                case 'B': p = W_BISHOP; break; case 'R': p = W_ROOK; break;
                case 'Q': p = W_QUEEN; break; case 'K': p = W_KING; break;
                case 'p': p = B_PAWN; break; case 'n': p = B_KNIGHT; break;
                case 'b': p = B_BISHOP; break; case 'r': p = B_ROOK; break;
                case 'q': p = B_QUEEN; break; case 'k': p = B_KING; break;
                default: return false;
            }
            set_bit(new_pieces[p], sq);
            Color pc = piece_color(p);
            PieceType pt = piece_type(p);
            set_bit(new_colors[pc], sq);
            set_bit(new_colors[BOTH], sq);
            new_mailbox[sq] = p;
            int map_sq = Eval::get_sq(pc, sq);
            new_mg[pc] += Eval::PieceValueMG[pt] + Eval::mg_table[pt][map_sq];
            new_eg[pc] += Eval::PieceValueEG[pt] + Eval::eg_table[pt][map_sq];
            if (pt == KNIGHT || pt == BISHOP) new_phase += 1;
            else if (pt == ROOK) new_phase += 2;
            else if (pt == QUEEN) new_phase += 4;
            new_total_pieces++;
            if (pt == PAWN) new_pawn_cnt[pc]++;
            else if (pt == KNIGHT) { new_minor_cnt[pc]++; new_npm += 3; }
            else if (pt == BISHOP) { new_minor_cnt[pc]++; new_bishop_cnt[pc]++; new_npm += 3; }
            else if (pt == ROOK) { new_major_cnt[pc]++; new_npm += 5; }
            else if (pt == QUEEN) { new_major_cnt[pc]++; new_npm += 9; }
            c++;
        }
    }
    if (r != 0 || c != 8) return false;

    if (std::popcount(new_pieces[W_KING]) != 1 || std::popcount(new_pieces[B_KING]) != 1) {
        return false;
    }
    // No pawns on rank 1 or rank 8
    if ((new_pieces[W_PAWN] | new_pieces[B_PAWN]) & 0xFF000000000000FFULL) {
        return false;
    }

    int new_castle = 0;
    for (char ch : castling) {
        if (ch == 'K' && new_mailbox[E1] == W_KING && new_mailbox[H1] == W_ROOK) new_castle |= WK;
        else if (ch == 'Q' && new_mailbox[E1] == W_KING && new_mailbox[A1] == W_ROOK) new_castle |= WQ;
        else if (ch == 'k' && new_mailbox[E8] == B_KING && new_mailbox[H8] == B_ROOK) new_castle |= BK;
        else if (ch == 'q' && new_mailbox[E8] == B_KING && new_mailbox[A8] == B_ROOK) new_castle |= BQ;
    }

    Square new_ep = NO_SQ;
    if (ep != "-" && ep.size() == 2) {
        int f = ep[0] - 'a';
        int r_ep = ep[1] - '1';
        int expected_rank = (new_side == WHITE) ? 5 : 2;
        if (f >= 0 && f <= 7 && r_ep == expected_rank) {
            Square ep_sq = static_cast<Square>(r_ep * 8 + f);
            Square pawn_sq = static_cast<Square>((new_side == WHITE) ? (ep_sq - 8) : (ep_sq + 8));
            Square start_sq = static_cast<Square>((new_side == WHITE) ? (ep_sq + 8) : (ep_sq - 8));
            Piece expected_pawn = (new_side == WHITE) ? B_PAWN : W_PAWN;
            if (new_mailbox[ep_sq] == EMPTY_PIECE && new_mailbox[start_sq] == EMPTY_PIECE && new_mailbox[pawn_sq] == expected_pawn) {
                new_ep = ep_sq;
            }
        }
    }

    int new_half = 0;
    if (!half.empty()) {
        try {
            new_half = std::max(0, std::stoi(half));
        } catch (const std::exception&) {
            new_half = 0;
        }
    }
    int new_full = 1;
    if (!full.empty()) {
        try {
            new_full = std::max(1, std::stoi(full));
        } catch (const std::exception&) {
            new_full = 1;
        }
    }

    // Check that the side NOT to move is not already in check
    std::swap(pieces, new_pieces);
    std::swap(colors[0], new_colors[0]);
    std::swap(colors[1], new_colors[1]);
    std::swap(colors[2], new_colors[2]);
    bool opp_in_check = is_in_check((new_side == WHITE) ? BLACK : WHITE);
    if (opp_in_check) {
        std::swap(pieces, new_pieces);
        std::swap(colors[0], new_colors[0]);
        std::swap(colors[1], new_colors[1]);
        std::swap(colors[2], new_colors[2]);
        return false;
    }

    mailbox = new_mailbox;
    side_to_move = new_side;
    en_passant = new_ep;
    castle_rights = new_castle;
    half_moves = new_half;
    full_moves = new_full;
    state_ply = 0;
    mg_val[WHITE] = new_mg[WHITE]; mg_val[BLACK] = new_mg[BLACK];
    eg_val[WHITE] = new_eg[WHITE]; eg_val[BLACK] = new_eg[BLACK];
    game_phase = new_phase;
    npm = new_npm;
    pawn_cnt[WHITE] = new_pawn_cnt[WHITE]; pawn_cnt[BLACK] = new_pawn_cnt[BLACK];
    minor_cnt[WHITE] = new_minor_cnt[WHITE]; minor_cnt[BLACK] = new_minor_cnt[BLACK];
    bishop_cnt[WHITE] = new_bishop_cnt[WHITE]; bishop_cnt[BLACK] = new_bishop_cnt[BLACK];
    major_cnt[WHITE] = new_major_cnt[WHITE]; major_cnt[BLACK] = new_major_cnt[BLACK];
    total_pieces = new_total_pieces;

    compute_hash();
    if (accum_history.size() < state_history.size()) {
        accum_history.resize(state_history.size());
        accum_idx.resize(state_history.size());
        accum_gen.resize(state_history.size());
        dirty_history.resize(state_history.size());
    }
    accum_idx[0] = 0;
    accum_gen[0] = {0, 0};
    for (auto& side : finny_table.entries) {
        for (auto& entry : side) {
            entry.gen = 0;
        }
    }
    return true;
}

void Board::ensure_accumulator() const {
    uint32_t gen = NNUE::current_generation();
    int cur_idx = accum_idx[state_ply];
    if (accum_gen[cur_idx][WHITE] == gen && accum_gen[cur_idx][BLACK] == gen) return;

    NNUE::Accumulator& cur = accum_history[cur_idx];
    for (int c = 0; c < 2; ++c) {
        Color perspective = static_cast<Color>(c);
        if (accum_gen[cur_idx][c] == gen) continue;

        int p = state_ply;
        bool need_refresh = false;
        while (p > 0 && accum_gen[accum_idx[p]][c] != gen) {
            if (dirty_history[p].refresh[c] || (state_ply - p) > 8) {
                need_refresh = true;
                break;
            }
            --p;
        }

        if (need_refresh || accum_gen[accum_idx[p]][c] != gen) {
            NNUE::refresh_perspective(*this, perspective, finny_table, cur);
            accum_gen[cur_idx][c] = gen;
        } else {
            Square ksq = static_cast<Square>(std::countr_zero(pieces[(perspective == WHITE) ? W_KING : B_KING]));
            for (int i = p + 1; i <= state_ply; ++i) {
                int src_idx = accum_idx[i - 1];
                int dst_idx = accum_idx[i];
                if (src_idx != dst_idx) {
                    NNUE::apply_dirty_perspective(perspective, ksq, accum_history[src_idx], accum_history[dst_idx], dirty_history[i]);
                    accum_gen[dst_idx][c] = gen;
                }
            }
        }
    }
}

void Board::copy_from(const Board& src) {
    pieces = src.pieces;
    colors[0] = src.colors[0];
    colors[1] = src.colors[1];
    colors[2] = src.colors[2];
    mailbox = src.mailbox;
    side_to_move = src.side_to_move;
    en_passant = src.en_passant;
    castle_rights = src.castle_rights;
    half_moves = src.half_moves;
    full_moves = src.full_moves;
    hash_key = src.hash_key;
    pawn_key = src.pawn_key;
    non_pawn_key[0] = src.non_pawn_key[0];
    non_pawn_key[1] = src.non_pawn_key[1];
    minor_key = src.minor_key;
    mg_val[0] = src.mg_val[0];
    mg_val[1] = src.mg_val[1];
    eg_val[0] = src.eg_val[0];
    eg_val[1] = src.eg_val[1];
    game_phase = src.game_phase;
    npm = src.npm;
    pawn_cnt[0] = src.pawn_cnt[0];
    pawn_cnt[1] = src.pawn_cnt[1];
    minor_cnt[0] = src.minor_cnt[0];
    minor_cnt[1] = src.minor_cnt[1];
    bishop_cnt[0] = src.bishop_cnt[0];
    bishop_cnt[1] = src.bishop_cnt[1];
    major_cnt[0] = src.major_cnt[0];
    major_cnt[1] = src.major_cnt[1];
    total_pieces = src.total_pieces;
    state_ply = src.state_ply;

    size_t needed = static_cast<size_t>(src.state_ply + 130);
    if (state_history.size() < needed) state_history.resize(needed);
    if (accum_history.size() < needed) accum_history.resize(needed);
    if (accum_idx.size() < needed) accum_idx.resize(needed);
    if (accum_gen.size() < needed) accum_gen.resize(needed);
    if (dirty_history.size() < needed) dirty_history.resize(needed);

    if (src.state_ply > 0) {
        std::copy_n(src.state_history.data(), src.state_ply, state_history.data());
    }
    for (int i = 0; i < src.state_ply; ++i) {
        accum_idx[i] = i;
        accum_gen[i] = {0, 0};
    }
    accum_idx[src.state_ply] = src.state_ply;
    for (auto& side : finny_table.entries) {
        for (auto& entry : side) {
            entry.gen = 0;
        }
    }
    uint32_t gen = NNUE::current_generation();
    int src_cur = src.accum_idx[src.state_ply];
    for (int c = 0; c < 2; ++c) {
        if (src.accum_gen[src_cur][c] == gen) {
            std::memcpy(
                (c == WHITE) ? accum_history[src.state_ply].w : accum_history[src.state_ply].b,
                (c == WHITE) ? src.accum_history[src_cur].w : src.accum_history[src_cur].b,
                NNUE::HIDDEN_SIZE * sizeof(int16_t)
            );
            accum_gen[src.state_ply][c] = gen;
        } else {
            accum_gen[src.state_ply][c] = 0;
            if (src.state_ply > 0) {
                dirty_history[src.state_ply].refresh[c] = true;
            }
        }
    }
}

bool Board::is_attacked_occ(Square sq, Color attacker, U64 occ) const {
    if (attacker == WHITE) {
        if (Bitboards::PawnAttacks[BLACK][sq] & pieces[W_PAWN]) return true;
        if (Bitboards::KnightAttacks[sq] & pieces[W_KNIGHT]) return true;
        if (Bitboards::KingAttacks[sq] & pieces[W_KING]) return true;
        U64 b_att = Magic::get_bishop_attacks(sq, occ);
        if (b_att & (pieces[W_BISHOP] | pieces[W_QUEEN])) return true;
        U64 r_att = Magic::get_rook_attacks(sq, occ);
        if (r_att & (pieces[W_ROOK] | pieces[W_QUEEN])) return true;
    } else {
        if (Bitboards::PawnAttacks[WHITE][sq] & pieces[B_PAWN]) return true;
        if (Bitboards::KnightAttacks[sq] & pieces[B_KNIGHT]) return true;
        if (Bitboards::KingAttacks[sq] & pieces[B_KING]) return true;
        U64 b_att = Magic::get_bishop_attacks(sq, occ);
        if (b_att & (pieces[B_BISHOP] | pieces[B_QUEEN])) return true;
        U64 r_att = Magic::get_rook_attacks(sq, occ);
        if (r_att & (pieces[B_ROOK] | pieces[B_QUEEN])) return true;
    }
    return false;
}

bool Board::is_attacked(Square sq, Color attacker) const {
    return is_attacked_occ(sq, attacker, colors[BOTH]);
}

U64 Board::checkers_for(Color c) const {
    Color them = (c == WHITE) ? BLACK : WHITE;
    U64 king_bb = pieces[(c == WHITE) ? W_KING : B_KING];
    if (!king_bb) return 0ULL;
    Square ksq = static_cast<Square>(lsb(king_bb));
    U64 occ_all = colors[BOTH];
    return (Bitboards::PawnAttacks[c][ksq] & pieces[(them == WHITE) ? W_PAWN : B_PAWN])
         | (Bitboards::KnightAttacks[ksq] & pieces[(them == WHITE) ? W_KNIGHT : B_KNIGHT])
         | (Magic::get_bishop_attacks(ksq, occ_all) & (pieces[(them == WHITE) ? W_BISHOP : B_BISHOP] | pieces[(them == WHITE) ? W_QUEEN : B_QUEEN]))
         | (Magic::get_rook_attacks(ksq, occ_all) & (pieces[(them == WHITE) ? W_ROOK : B_ROOK] | pieces[(them == WHITE) ? W_QUEEN : B_QUEEN]));
}

U64 Board::blockers_for_king(Color c) const {
    Color them = (c == WHITE) ? BLACK : WHITE;
    U64 king_bb = pieces[(c == WHITE) ? W_KING : B_KING];
    if (!king_bb) return 0ULL;
    Square ksq = static_cast<Square>(lsb(king_bb));
    U64 snipers = (Magic::get_rook_attacks(ksq, 0ULL) & (pieces[(them == WHITE) ? W_ROOK : B_ROOK] | pieces[(them == WHITE) ? W_QUEEN : B_QUEEN]))
                | (Magic::get_bishop_attacks(ksq, 0ULL) & (pieces[(them == WHITE) ? W_BISHOP : B_BISHOP] | pieces[(them == WHITE) ? W_QUEEN : B_QUEEN]));
    U64 blockers = 0ULL;
    U64 occ_all = colors[BOTH];
    while (snipers) {
        Square ssq = static_cast<Square>(pop_lsb(snipers));
        U64 b = Bitboards::BetweenBB[ksq][ssq] & occ_all;
        if (b && !(b & (b - 1))) {
            blockers |= b;
        }
    }
    return blockers;
}

bool Board::is_legal(Move m, U64 checkers, U64 blockers) const {
    Color us = side_to_move;
    Color them = (us == WHITE) ? BLACK : WHITE;
    U64 king_bb = pieces[(us == WHITE) ? W_KING : B_KING];
    if (!king_bb) return false;
    Square ksq = static_cast<Square>(lsb(king_bb));
    Square from = m.from();
    Square to = m.to();
    uint16_t flags = m.flags();

    if (flags == EP_CAPTURE) {
        Square capsq = static_cast<Square>((us == WHITE) ? (to - 8) : (to + 8));
        U64 occ_after = (colors[BOTH] ^ (1ULL << from) ^ (1ULL << capsq)) | (1ULL << to);
        return !(Magic::get_rook_attacks(ksq, occ_after) & (pieces[(them == WHITE) ? W_ROOK : B_ROOK] | pieces[(them == WHITE) ? W_QUEEN : B_QUEEN]))
            && !(Magic::get_bishop_attacks(ksq, occ_after) & (pieces[(them == WHITE) ? W_BISHOP : B_BISHOP] | pieces[(them == WHITE) ? W_QUEEN : B_QUEEN]))
            && !(Bitboards::KnightAttacks[ksq] & pieces[(them == WHITE) ? W_KNIGHT : B_KNIGHT])
            && !(Bitboards::PawnAttacks[us][ksq] & (pieces[(them == WHITE) ? W_PAWN : B_PAWN] & ~(1ULL << capsq)));
    }

    if (from == ksq) {
        if (flags == KING_CASTLE || flags == QUEEN_CASTLE) {
            return true;
        }
        U64 occ_no_king = colors[BOTH] ^ (1ULL << ksq);
        return !is_attacked_occ(to, them, occ_no_king);
    }

    if (checkers) {
        if (checkers & (checkers - 1)) return false;
        Square csq = static_cast<Square>(lsb(checkers));
        if (!((1ULL << to) & (checkers | Bitboards::BetweenBB[ksq][csq]))) {
            return false;
        }
    }

    return !(blockers & (1ULL << from)) || (Bitboards::LineBB[from][to] & (1ULL << ksq));
}

bool Board::is_legal(Move m) const {
    return is_legal(m, checkers_for(side_to_move), blockers_for_king(side_to_move));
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
    if (state_ply + 1 >= (int)state_history.size()) {
        size_t new_sz = state_history.size() * 2;
        state_history.resize(new_sz);
        accum_history.resize(new_sz);
        accum_idx.resize(new_sz);
        accum_gen.resize(new_sz);
        dirty_history.resize(new_sz);
    }
    int hist_idx = state_ply;
    state_history[hist_idx] = {en_passant, castle_rights, half_moves, hash_key, pawn_key,
                                {non_pawn_key[WHITE], non_pawn_key[BLACK]},
                                minor_key,
                                {mg_val[WHITE], mg_val[BLACK]}, {eg_val[WHITE], eg_val[BLACK]},
                                game_phase, npm,
                                {pawn_cnt[WHITE], pawn_cnt[BLACK]},
                                {minor_cnt[WHITE], minor_cnt[BLACK]},
                                {bishop_cnt[WHITE], bishop_cnt[BLACK]},
                                {major_cnt[WHITE], major_cnt[BLACK]},
                                total_pieces, EMPTY_PIECE};
    accum_idx[hist_idx + 1] = hist_idx + 1;
    accum_gen[hist_idx + 1] = {0, 0};
    NNUE::DirtyPiece& dp = dirty_history[hist_idx + 1];
    dp.num_add = 0;
    dp.num_sub = 0;
    
    Square from = m.from();
    Square to = m.to();
    uint16_t flags = m.flags();
    
    Piece p = piece_on(from);
    Piece captured = piece_on(to);
    Color us = side_to_move;
    Color them = (us == WHITE) ? BLACK : WHITE;

    if (piece_type(p) == KING) {
        dp.refresh[us] = (NNUE::king_bucket_hm(us, from) != NNUE::king_bucket_hm(us, to));
        dp.refresh[them] = false;
    } else {
        dp.refresh[WHITE] = false;
        dp.refresh[BLACK] = false;
    }

    // Precompute (before any piece mutation) whether the existing en-passant
    // square could actually be captured by "us" -- matches the same
    // condition used when this key was originally added to the hash.
    bool old_ep_capturable = false;
    if (en_passant != NO_SQ) {
        U64 ep_pawns = pieces[(us == WHITE) ? W_PAWN : B_PAWN];
        old_ep_capturable = ep_is_capturable(us, ep_pawns, en_passant);
    }

    state_history[hist_idx].captured = captured;
    const bool use_nnue = NNUE::is_enabled();
    
    // Remove piece from source
    clear_bit(pieces[p], from);
    clear_bit(colors[us], from);
    clear_bit(colors[BOTH], from);
    update_hash_piece(p, from);
    if (piece_type(p) == PAWN) pawn_key ^= Zobrist::piece_keys[p][from];
    else {
        non_pawn_key[us] ^= Zobrist::piece_keys[p][from];
        PieceType pt = piece_type(p);
        if (pt == KNIGHT || pt == BISHOP || pt == KING) minor_key ^= Zobrist::piece_keys[p][from];
    }
    if (!use_nnue) remove_piece_value(p, from);
    mailbox[from] = EMPTY_PIECE;
    dp.sub[dp.num_sub++] = {static_cast<uint8_t>(p), static_cast<uint8_t>(from)};

    // Handle capture
    if (captured != EMPTY_PIECE && flags != EP_CAPTURE) {
        clear_bit(pieces[captured], to);
        clear_bit(colors[them], to);
        clear_bit(colors[BOTH], to);
        update_hash_piece(captured, to);
        PieceType cap_pt = piece_type(captured);
        if (cap_pt == PAWN) pawn_key ^= Zobrist::piece_keys[captured][to];
        else {
            non_pawn_key[them] ^= Zobrist::piece_keys[captured][to];
            if (cap_pt == KNIGHT || cap_pt == BISHOP || cap_pt == KING) minor_key ^= Zobrist::piece_keys[captured][to];
        }
        if (!use_nnue) remove_piece_value(captured, to);
        total_pieces--;
        if (cap_pt == PAWN) pawn_cnt[them]--;
        else if (cap_pt == KNIGHT) { minor_cnt[them]--; npm -= 3; }
        else if (cap_pt == BISHOP) { minor_cnt[them]--; bishop_cnt[them]--; npm -= 3; }
        else if (cap_pt == ROOK) { major_cnt[them]--; npm -= 5; }
        else if (cap_pt == QUEEN) { major_cnt[them]--; npm -= 9; }
        dp.sub[dp.num_sub++] = {static_cast<uint8_t>(captured), static_cast<uint8_t>(to)};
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
        if (!use_nnue) remove_piece_value(cap_p, cap_sq);
        total_pieces--;
        pawn_cnt[them]--;
        mailbox[cap_sq] = EMPTY_PIECE;
        dp.sub[dp.num_sub++] = {static_cast<uint8_t>(cap_p), static_cast<uint8_t>(cap_sq)};
    }

    // Handle Promotion
    Piece place_piece = p;
    if (flags >= N_PROMO && flags <= Q_PROMO_CAP) {
        int promo_type = (flags & 3);
        place_piece = static_cast<Piece>((us == WHITE ? W_KNIGHT : B_KNIGHT) + promo_type);
        pawn_cnt[us]--;
        if (promo_type == 0) { minor_cnt[us]++; npm += 3; }
        else if (promo_type == 1) { minor_cnt[us]++; bishop_cnt[us]++; npm += 3; }
        else if (promo_type == 2) { major_cnt[us]++; npm += 5; }
        else if (promo_type == 3) { major_cnt[us]++; npm += 9; }
    }

    // Place piece at destination (overwrites any regular-capture mailbox
    // entry at `to` too, so that case needs no separate mailbox clear above)
    set_bit(pieces[place_piece], to);
    set_bit(colors[us], to);
    set_bit(colors[BOTH], to);
    update_hash_piece(place_piece, to);
    if (piece_type(place_piece) == PAWN) pawn_key ^= Zobrist::piece_keys[place_piece][to];
    else {
        non_pawn_key[us] ^= Zobrist::piece_keys[place_piece][to];
        PieceType place_pt = piece_type(place_piece);
        if (place_pt == KNIGHT || place_pt == BISHOP || place_pt == KING) minor_key ^= Zobrist::piece_keys[place_piece][to];
    }
    if (!use_nnue) add_piece_value(place_piece, to);
    mailbox[to] = place_piece;
    dp.add[dp.num_add++] = {static_cast<uint8_t>(place_piece), static_cast<uint8_t>(to)};

    // Castling
    if (flags == KING_CASTLE) {
        Square r_from = (us == WHITE) ? H1 : H8;
        Square r_to = (us == WHITE) ? F1 : F8;
        Piece r = (us == WHITE) ? W_ROOK : B_ROOK;
        clear_bit(pieces[r], r_from); clear_bit(colors[us], r_from); clear_bit(colors[BOTH], r_from);
        set_bit(pieces[r], r_to); set_bit(colors[us], r_to); set_bit(colors[BOTH], r_to);
        update_hash_piece(r, r_from); update_hash_piece(r, r_to);
        non_pawn_key[us] ^= Zobrist::piece_keys[r][r_from] ^ Zobrist::piece_keys[r][r_to];
        if (!use_nnue) { remove_piece_value(r, r_from); add_piece_value(r, r_to); }
        mailbox[r_from] = EMPTY_PIECE; mailbox[r_to] = r;
        dp.sub[dp.num_sub++] = {static_cast<uint8_t>(r), static_cast<uint8_t>(r_from)};
        dp.add[dp.num_add++] = {static_cast<uint8_t>(r), static_cast<uint8_t>(r_to)};
    } else if (flags == QUEEN_CASTLE) {
        Square r_from = (us == WHITE) ? A1 : A8;
        Square r_to = (us == WHITE) ? D1 : D8;
        Piece r = (us == WHITE) ? W_ROOK : B_ROOK;
        clear_bit(pieces[r], r_from); clear_bit(colors[us], r_from); clear_bit(colors[BOTH], r_from);
        set_bit(pieces[r], r_to); set_bit(colors[us], r_to); set_bit(colors[BOTH], r_to);
        update_hash_piece(r, r_from); update_hash_piece(r, r_to);
        non_pawn_key[us] ^= Zobrist::piece_keys[r][r_from] ^ Zobrist::piece_keys[r][r_to];
        if (!use_nnue) { remove_piece_value(r, r_from); add_piece_value(r, r_to); }
        mailbox[r_from] = EMPTY_PIECE; mailbox[r_to] = r;
        dp.sub[dp.num_sub++] = {static_cast<uint8_t>(r), static_cast<uint8_t>(r_from)};
        dp.add[dp.num_add++] = {static_cast<uint8_t>(r), static_cast<uint8_t>(r_to)};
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
    static constexpr int castling_rights_update[64] = {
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
}

void Board::unmake_move(Move m) {
    state_ply--;
    const State& state = state_history[state_ply];
    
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
    } else {
        clear_bit(pieces[p], to);
    }
    
    // Move piece back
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
    non_pawn_key[WHITE] = state.non_pawn_hash[WHITE];
    non_pawn_key[BLACK] = state.non_pawn_hash[BLACK];
    minor_key = state.minor_hash;
    mg_val[WHITE] = state.mg_val[WHITE]; mg_val[BLACK] = state.mg_val[BLACK];
    eg_val[WHITE] = state.eg_val[WHITE]; eg_val[BLACK] = state.eg_val[BLACK];
    game_phase = state.game_phase;
    npm = state.npm;
    pawn_cnt[WHITE] = state.pawn_cnt[WHITE]; pawn_cnt[BLACK] = state.pawn_cnt[BLACK];
    minor_cnt[WHITE] = state.minor_cnt[WHITE]; minor_cnt[BLACK] = state.minor_cnt[BLACK];
    bishop_cnt[WHITE] = state.bishop_cnt[WHITE]; bishop_cnt[BLACK] = state.bishop_cnt[BLACK];
    major_cnt[WHITE] = state.major_cnt[WHITE]; major_cnt[BLACK] = state.major_cnt[BLACK];
    total_pieces = state.total_pieces;

    side_to_move = us;
    if (us == BLACK) full_moves--;
}

void Board::make_null_move() {
    if (state_ply + 1 >= (int)state_history.size()) {
        size_t new_sz = state_history.size() * 2;
        state_history.resize(new_sz);
        accum_history.resize(new_sz);
        accum_idx.resize(new_sz);
        accum_gen.resize(new_sz);
        dirty_history.resize(new_sz);
    }
    state_history[state_ply] = {en_passant, castle_rights, half_moves, hash_key, pawn_key,
                                {non_pawn_key[WHITE], non_pawn_key[BLACK]},
                                minor_key,
                                {mg_val[WHITE], mg_val[BLACK]}, {eg_val[WHITE], eg_val[BLACK]},
                                game_phase, npm,
                                {pawn_cnt[WHITE], pawn_cnt[BLACK]},
                                {minor_cnt[WHITE], minor_cnt[BLACK]},
                                {bishop_cnt[WHITE], bishop_cnt[BLACK]},
                                {major_cnt[WHITE], major_cnt[BLACK]},
                                total_pieces, EMPTY_PIECE};
    half_moves = 0;
    accum_idx[state_ply + 1] = accum_idx[state_ply];
    dirty_history[state_ply + 1].num_add = 0;
    dirty_history[state_ply + 1].num_sub = 0;
    dirty_history[state_ply + 1].refresh[WHITE] = false;
    dirty_history[state_ply + 1].refresh[BLACK] = false;
    if (en_passant != NO_SQ) {
        U64 ep_pawns = pieces[(side_to_move == WHITE) ? W_PAWN : B_PAWN];
        if (ep_is_capturable(side_to_move, ep_pawns, en_passant)) {
            hash_key ^= Zobrist::enpassant_keys[en_passant % 8];
        }
        en_passant = NO_SQ;
    }
    hash_key ^= Zobrist::side_key;
    side_to_move = (side_to_move == WHITE) ? BLACK : WHITE;
    state_ply++;
}

void Board::unmake_null_move() {
    state_ply--;
    const State& state = state_history[state_ply];
    en_passant = state.ep;
    half_moves = state.half_moves;
    hash_key = state.hash;
    side_to_move = (side_to_move == WHITE) ? BLACK : WHITE;
}

bool Board::gives_check(Move m) const {
    Color us = side_to_move;
    Color them = (us == WHITE) ? BLACK : WHITE;
    U64 their_king_bb = pieces[(them == WHITE) ? W_KING : B_KING];
    if (!their_king_bb) return false;
    Square ksq = static_cast<Square>(std::countr_zero(their_king_bb));

    Square from = m.from();
    Square to = m.to();
    uint16_t flags = m.flags();

    Piece p = piece_on(from);
    if (p == EMPTY_PIECE) return false;
    PieceType pt = piece_type(p);
    if (flags >= N_PROMO && flags <= Q_PROMO_CAP) {
        pt = static_cast<PieceType>(KNIGHT + (flags & 3));
    }

    U64 from_bb = 1ULL << from;
    U64 to_bb = 1ULL << to;
    U64 occ_after = (colors[BOTH] ^ from_bb) | to_bb;
    U64 r_from_bb = 0;
    U64 r_to_bb = 0;
    if (flags == EP_CAPTURE) {
        Square cap_sq = (us == WHITE) ? static_cast<Square>(to - 8) : static_cast<Square>(to + 8);
        occ_after &= ~(1ULL << cap_sq);
    } else if (flags == KING_CASTLE) {
        r_from_bb = 1ULL << ((us == WHITE) ? H1 : H8);
        r_to_bb   = 1ULL << ((us == WHITE) ? F1 : F8);
        occ_after = (occ_after & ~r_from_bb) | r_to_bb;
    } else if (flags == QUEEN_CASTLE) {
        r_from_bb = 1ULL << ((us == WHITE) ? A1 : A8);
        r_to_bb   = 1ULL << ((us == WHITE) ? D1 : D8);
        occ_after = (occ_after & ~r_from_bb) | r_to_bb;
    }

    switch (pt) {
        case PAWN:
            if (Bitboards::PawnAttacks[them][ksq] & to_bb) return true;
            break;
        case KNIGHT:
            if (Bitboards::KnightAttacks[ksq] & to_bb) return true;
            break;
        case BISHOP:
            if (Magic::get_bishop_attacks(ksq, occ_after) & to_bb) return true;
            break;
        case ROOK:
            if (Magic::get_rook_attacks(ksq, occ_after) & to_bb) return true;
            break;
        case QUEEN:
            if ((Magic::get_bishop_attacks(ksq, occ_after) | Magic::get_rook_attacks(ksq, occ_after)) & to_bb) return true;
            break;
        default:
            break;
    }

    U64 b_sliders = (pieces[(us == WHITE) ? W_BISHOP : B_BISHOP] | pieces[(us == WHITE) ? W_QUEEN : B_QUEEN]) & ~from_bb;
    if (b_sliders && (Magic::get_bishop_attacks(ksq, occ_after) & b_sliders)) return true;

    U64 r_sliders = ((pieces[(us == WHITE) ? W_ROOK : B_ROOK] | pieces[(us == WHITE) ? W_QUEEN : B_QUEEN]) & ~from_bb & ~r_from_bb) | r_to_bb;
    if (r_sliders && (Magic::get_rook_attacks(ksq, occ_after) & r_sliders)) return true;

    return false;
}

bool Board::is_pseudo_legal(uint16_t move_bits) const {
    if (move_bits == 0) return false;
    Move m(move_bits);
    Square from = m.from();
    Square to = m.to();
    if (from == to) return false;

    Piece p = piece_on(from);
    if (p == EMPTY_PIECE) return false;
    Color us = side_to_move;
    if (piece_color(p) != us) return false;

    Piece target = piece_on(to);
    if (target != EMPTY_PIECE && piece_color(target) == us) return false;

    uint16_t flags = m.flags();
    PieceType pt = piece_type(p);

    if (pt == PAWN) {
        Color them = (us == WHITE) ? BLACK : WHITE;
        int push_dir = (us == WHITE) ? 8 : -8;
        int to_rank = to / 8;
        bool is_promo_rank = (us == WHITE) ? (to_rank == 7) : (to_rank == 0);

        if (flags == QUIET) {
            return target == EMPTY_PIECE && !is_promo_rank &&
                   static_cast<int>(to) == static_cast<int>(from) + push_dir;
        }
        if (flags == DOUBLE_PAWN) {
            int from_rank = from / 8;
            if (target != EMPTY_PIECE) return false;
            if (us == WHITE && from_rank != 1) return false;
            if (us == BLACK && from_rank != 6) return false;
            if (static_cast<int>(to) != static_cast<int>(from) + 2 * push_dir) return false;
            return piece_on(static_cast<Square>(static_cast<int>(from) + push_dir)) == EMPTY_PIECE;
        }
        if (flags == CAPTURE) {
            return target != EMPTY_PIECE && !is_promo_rank &&
                   (Bitboards::PawnAttacks[us][from] & (1ULL << to)) != 0;
        }
        if (flags == EP_CAPTURE) {
            if (to != en_passant || target != EMPTY_PIECE) return false;
            if (!(Bitboards::PawnAttacks[us][from] & (1ULL << to))) return false;
            Square ep_pawn_sq = static_cast<Square>(static_cast<int>(to) - push_dir);
            return piece_on(ep_pawn_sq) == (them == WHITE ? W_PAWN : B_PAWN);
        }
        if (flags >= N_PROMO && flags <= Q_PROMO) {
            return target == EMPTY_PIECE && is_promo_rank &&
                   static_cast<int>(to) == static_cast<int>(from) + push_dir;
        }
        if (flags >= N_PROMO_CAP && flags <= Q_PROMO_CAP) {
            return target != EMPTY_PIECE && is_promo_rank &&
                   (Bitboards::PawnAttacks[us][from] & (1ULL << to)) != 0;
        }
        return false;
    }

    if (flags == KING_CASTLE) {
        if (pt != KING) return false;
        if (us == WHITE) {
            return from == E1 && to == G1 && (castle_rights & WK) &&
                   piece_on(H1) == W_ROOK &&
                   !get_bit(occ(), F1) && !get_bit(occ(), G1) &&
                   !is_in_check(WHITE) && !is_attacked(F1, BLACK) && !is_attacked(G1, BLACK);
        } else {
            return from == E8 && to == G8 && (castle_rights & BK) &&
                   piece_on(H8) == B_ROOK &&
                   !get_bit(occ(), F8) && !get_bit(occ(), G8) &&
                   !is_in_check(BLACK) && !is_attacked(F8, WHITE) && !is_attacked(G8, WHITE);
        }
    }
    if (flags == QUEEN_CASTLE) {
        if (pt != KING) return false;
        if (us == WHITE) {
            return from == E1 && to == C1 && (castle_rights & WQ) &&
                   piece_on(A1) == W_ROOK &&
                   !get_bit(occ(), D1) && !get_bit(occ(), C1) && !get_bit(occ(), B1) &&
                   !is_in_check(WHITE) && !is_attacked(D1, BLACK) && !is_attacked(C1, BLACK);
        } else {
            return from == E8 && to == C8 && (castle_rights & BQ) &&
                   piece_on(A8) == B_ROOK &&
                   !get_bit(occ(), D8) && !get_bit(occ(), C8) && !get_bit(occ(), B8) &&
                   !is_in_check(BLACK) && !is_attacked(D8, WHITE) && !is_attacked(C8, WHITE);
        }
    }

    if (flags == QUIET && target != EMPTY_PIECE) return false;
    if (flags == CAPTURE && target == EMPTY_PIECE) return false;
    if (flags != QUIET && flags != CAPTURE) return false;

    U64 to_bb = 1ULL << to;
    switch (pt) {
        case KNIGHT: return (Bitboards::KnightAttacks[from] & to_bb) != 0;
        case BISHOP: return (Magic::get_bishop_attacks(from, occ()) & to_bb) != 0;
        case ROOK:   return (Magic::get_rook_attacks(from, occ()) & to_bb) != 0;
        case QUEEN:  return (Magic::get_queen_attacks(from, occ()) & to_bb) != 0;
        case KING:   return (Bitboards::KingAttacks[from] & to_bb) != 0;
        default:     return false;
    }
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
