#ifndef BOARD_H
#define BOARD_H

#include "types.h"
#include "zobrist.h"
#include "bitboard.h"
#include "nnue.h"
#include <array>
#include <vector>
#include <string>

class Board {
public:
    Board();
    // Tra ve false neu FEN khong hop le (khong dung 1 Vua moi ben) va GIU
    // NGUYEN the co cu. Truoc day tra ve void va nhan moi thu: mot FEN khong
    // co Vua lam is_in_check() goi lsb() tren bitboard rong -> o rac -> doc
    // ngoai bien -> SIGSEGV. Vi du that: `position fen khong-phai-fen`.
    bool set_fen(const std::string& fen);
    void print() const;
    
    // Core bitboards
    std::array<U64, 12> pieces;
    U64 colors[3]; // WHITE, BLACK, BOTH

    // O(1) square->piece lookup kept in sync with `pieces` by make_move/
    // unmake_move/set_fen. piece_on() is called 2-3x per make/unmake node
    // plus repeatedly from eval()/SEE/move ordering, so this replaces what
    // used to be a 12-bitboard linear scan on the hottest path in the engine.
    std::array<Piece, 64> mailbox;

    Color side_to_move;
    Square en_passant;
    int castle_rights;
    int half_moves;
    int full_moves;

    U64 hash_key;
    // Zobrist hash restricted to pawn placement only (a XOR-subset of
    // hash_key, reusing the same Zobrist::piece_keys entries for W_PAWN/
    // B_PAWN). Lets eval() cache pawn-structure-only terms in a small pawn
    // hash table keyed by this instead of recomputing them every call.
    U64 pawn_key;
    U64 non_pawn_key[2];
    U64 minor_key;

    // Incremental material+PST running totals (White, Black) and game
    // phase, maintained by make_move (see add_piece_value/remove_piece_value
    // in board.cpp) and restored wholesale by unmake_move via State, exactly
    // like hash_key/pawn_key above. Lets eval() read these in O(1) instead
    // of rescanning all 12 piece bitboards + PST tables every call.
    int mg_val[2];
    int eg_val[2];
    int game_phase;
    int npm;
    uint8_t pawn_cnt[2];
    uint8_t minor_cnt[2];
    uint8_t bishop_cnt[2];
    uint8_t major_cnt[2];
    uint8_t total_pieces;

    inline U64 occ() const { return colors[BOTH]; }
    inline U64 occ(Color c) const { return colors[c]; }
    inline Piece piece_on(Square sq) const { return mailbox[sq]; }

    void make_move(Move m);
    void unmake_move(Move m);
    void make_null_move();
    void unmake_null_move();

    struct State {
        Square ep;
        int castle;
        int half_moves;
        U64 hash;
        U64 pawn_hash;
        U64 non_pawn_hash[2];
        U64 minor_hash;
        int mg_val[2];
        int eg_val[2];
        int game_phase;
        int npm;
        uint8_t pawn_cnt[2];
        uint8_t minor_cnt[2];
        uint8_t bishop_cnt[2];
        uint8_t major_cnt[2];
        uint8_t total_pieces;
        Piece captured;
    };
    
    std::vector<State> state_history;
    mutable std::vector<NNUE::Accumulator> accum_history;
    mutable std::vector<int> accum_idx;
    mutable std::vector<std::array<uint32_t, 2>> accum_gen;
    std::vector<NNUE::DirtyPiece> dirty_history;
    mutable NNUE::FinnyTable finny_table;
    int state_ply;

    void ensure_accumulator() const;
    void copy_from(const Board& src);
    
    void compute_hash();
    void update_hash_piece(Piece p, Square sq);
    void add_piece_value(Piece p, Square sq);
    void remove_piece_value(Piece p, Square sq);
    void recompute_hce();

    bool is_in_check(Color c) const;
    bool is_attacked(Square sq, Color attacker) const;
    bool is_attacked_occ(Square sq, Color attacker, U64 occ) const;
    U64 checkers_for(Color c) const;
    U64 blockers_for_king(Color c) const;
    bool is_legal(Move m, U64 checkers, U64 blockers) const;
    bool is_legal(Move m) const;
    bool gives_check(Move m) const;
    bool is_pseudo_legal(uint16_t move_bits) const;
};

#endif
