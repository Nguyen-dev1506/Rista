#include "bitboard.h"

namespace Bitboards {
    U64 KnightAttacks[64];
    U64 KingAttacks[64];
    U64 PawnAttacks[2][64];
    U64 LineBB[64][64];
    U64 BetweenBB[64][64];

    U64 mask_knight(Square sq) {
        U64 bb = 0ULL, attacks = 0ULL;
        set_bit(bb, sq);
        attacks |= (bb >> 17) & 0x7F7F7F7F7F7F7F7FULL;
        attacks |= (bb >> 15) & 0xFEFEFEFEFEFEFEFEULL;
        attacks |= (bb >> 10) & 0x3F3F3F3F3F3F3F3FULL;
        attacks |= (bb >>  6) & 0xFCFCFCFCFCFCFCFCULL;
        attacks |= (bb << 17) & 0xFEFEFEFEFEFEFEFEULL;
        attacks |= (bb << 15) & 0x7F7F7F7F7F7F7F7FULL;
        attacks |= (bb << 10) & 0xFCFCFCFCFCFCFCFCULL;
        attacks |= (bb <<  6) & 0x3F3F3F3F3F3F3F3FULL;
        return attacks;
    }

    U64 mask_king(Square sq) {
        U64 bb = 0ULL, attacks = 0ULL;
        set_bit(bb, sq);
        attacks |= (bb >> 9) & 0x7F7F7F7F7F7F7F7FULL;
        attacks |= (bb >> 8);
        attacks |= (bb >> 7) & 0xFEFEFEFEFEFEFEFEULL;
        attacks |= (bb >> 1) & 0x7F7F7F7F7F7F7F7FULL;
        attacks |= (bb << 9) & 0xFEFEFEFEFEFEFEFEULL;
        attacks |= (bb << 8);
        attacks |= (bb << 7) & 0x7F7F7F7F7F7F7F7FULL;
        attacks |= (bb << 1) & 0xFEFEFEFEFEFEFEFEULL;
        return attacks;
    }

    U64 mask_pawn(Color c, Square sq) {
        U64 bb = 0ULL, attacks = 0ULL;
        set_bit(bb, sq);
        if (c == WHITE) {
            attacks |= (bb << 7) & 0x7F7F7F7F7F7F7F7FULL;
            attacks |= (bb << 9) & 0xFEFEFEFEFEFEFEFEULL;
        } else {
            attacks |= (bb >> 7) & 0xFEFEFEFEFEFEFEFEULL;
            attacks |= (bb >> 9) & 0x7F7F7F7F7F7F7F7FULL;
        }
        return attacks;
    }

    void init() {
        for (int sq = 0; sq < 64; sq++) {
            KnightAttacks[sq] = mask_knight((Square)sq);
            KingAttacks[sq] = mask_king((Square)sq);
            PawnAttacks[WHITE][sq] = mask_pawn(WHITE, (Square)sq);
            PawnAttacks[BLACK][sq] = mask_pawn(BLACK, (Square)sq);
        }

        for (int s1 = 0; s1 < 64; s1++) {
            for (int s2 = 0; s2 < 64; s2++) {
                LineBB[s1][s2] = 0ULL;
                BetweenBB[s1][s2] = 0ULL;
                if (s1 == s2) continue;

                int f1 = s1 & 7, r1 = s1 >> 3;
                int f2 = s2 & 7, r2 = s2 >> 3;
                int df = f2 - f1;
                int dr = r2 - r1;
                if (df != 0 && dr != 0 && (df != dr && df != -dr)) continue;

                int sf = (df > 0) ? 1 : (df < 0 ? -1 : 0);
                int sr = (dr > 0) ? 1 : (dr < 0 ? -1 : 0);

                U64 line = 0ULL;
                for (int f = f1, r = r1; f >= 0 && f < 8 && r >= 0 && r < 8; f += sf, r += sr) {
                    line |= (1ULL << (r * 8 + f));
                }
                for (int f = f1 - sf, r = r1 - sr; f >= 0 && f < 8 && r >= 0 && r < 8; f -= sf, r -= sr) {
                    line |= (1ULL << (r * 8 + f));
                }
                LineBB[s1][s2] = line;

                U64 between = 0ULL;
                for (int f = f1 + sf, r = r1 + sr; f != f2 || r != r2; f += sf, r += sr) {
                    between |= (1ULL << (r * 8 + f));
                }
                BetweenBB[s1][s2] = between;
            }
        }
    }
}
