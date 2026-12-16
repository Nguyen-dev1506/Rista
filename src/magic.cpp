#include "magic.h"
#include <random>
#include <cstring>

namespace Magic {
    U64 BishopMasks[64];
    U64 RookMasks[64];
    U64 AttackTable[107648];
    U64* BishopAttackPtr[64];
    U64* RookAttackPtr[64];
    U64 BishopMagics[64];
    U64 RookMagics[64];
    int BishopShifts[64];
    int RookShifts[64];

    U64 random_u64() {
        static std::mt19937_64 rng(12345); // Fixed seed for reproducibility
        return rng() & rng() & rng(); // Sparse random numbers
    }

    U64 rook_mask(int sq) {
        U64 r = 0;
        int tr = sq / 8, tc = sq % 8;
        for (int r1 = tr + 1; r1 <= 6; r1++) set_bit(r, (Square)(r1 * 8 + tc));
        for (int r1 = tr - 1; r1 >= 1; r1--) set_bit(r, (Square)(r1 * 8 + tc));
        for (int c1 = tc + 1; c1 <= 6; c1++) set_bit(r, (Square)(tr * 8 + c1));
        for (int c1 = tc - 1; c1 >= 1; c1--) set_bit(r, (Square)(tr * 8 + c1));
        return r;
    }

    U64 bishop_mask(int sq) {
        U64 r = 0;
        int tr = sq / 8, tc = sq % 8;
        for (int r1 = tr + 1, c1 = tc + 1; r1 <= 6 && c1 <= 6; r1++, c1++) set_bit(r, (Square)(r1 * 8 + c1));
        for (int r1 = tr + 1, c1 = tc - 1; r1 <= 6 && c1 >= 1; r1++, c1--) set_bit(r, (Square)(r1 * 8 + c1));
        for (int r1 = tr - 1, c1 = tc + 1; r1 >= 1 && c1 <= 6; r1--, c1++) set_bit(r, (Square)(r1 * 8 + c1));
        for (int r1 = tr - 1, c1 = tc - 1; r1 >= 1 && c1 >= 1; r1--, c1--) set_bit(r, (Square)(r1 * 8 + c1));
        return r;
    }

    U64 rook_attack(int sq, U64 block) {
        U64 r = 0;
        int tr = sq / 8, tc = sq % 8;
        for (int r1 = tr + 1; r1 <= 7; r1++) { set_bit(r, (Square)(r1 * 8 + tc)); if (block & (1ULL << (r1 * 8 + tc))) break; }
        for (int r1 = tr - 1; r1 >= 0; r1--) { set_bit(r, (Square)(r1 * 8 + tc)); if (block & (1ULL << (r1 * 8 + tc))) break; }
        for (int c1 = tc + 1; c1 <= 7; c1++) { set_bit(r, (Square)(tr * 8 + c1)); if (block & (1ULL << (tr * 8 + c1))) break; }
        for (int c1 = tc - 1; c1 >= 0; c1--) { set_bit(r, (Square)(tr * 8 + c1)); if (block & (1ULL << (tr * 8 + c1))) break; }
        return r;
    }

    U64 bishop_attack(int sq, U64 block) {
        U64 r = 0;
        int tr = sq / 8, tc = sq % 8;
        for (int r1 = tr + 1, c1 = tc + 1; r1 <= 7 && c1 <= 7; r1++, c1++) { set_bit(r, (Square)(r1 * 8 + c1)); if (block & (1ULL << (r1 * 8 + c1))) break; }
        for (int r1 = tr + 1, c1 = tc - 1; r1 <= 7 && c1 >= 0; r1++, c1--) { set_bit(r, (Square)(r1 * 8 + c1)); if (block & (1ULL << (r1 * 8 + c1))) break; }
        for (int r1 = tr - 1, c1 = tc + 1; r1 >= 0 && c1 <= 7; r1--, c1++) { set_bit(r, (Square)(r1 * 8 + c1)); if (block & (1ULL << (r1 * 8 + c1))) break; }
        for (int r1 = tr - 1, c1 = tc - 1; r1 >= 0 && c1 >= 0; r1--, c1--) { set_bit(r, (Square)(r1 * 8 + c1)); if (block & (1ULL << (r1 * 8 + c1))) break; }
        return r;
    }

    U64 set_occupancy(int index, int bits_in_mask, U64 attack_mask) {
        U64 occupancy = 0ULL;
        for (int count = 0; count < bits_in_mask; count++) {
            int sq = lsb(attack_mask);
            clear_bit(attack_mask, (Square)sq);
            if (index & (1 << count)) {
                occupancy |= (1ULL << sq);
            }
        }
        return occupancy;
    }

    U64 find_magic(int sq, int m, int is_bishop) {
        U64 mask = is_bishop ? bishop_mask(sq) : rook_mask(sq);
        int n = popcount(mask);
        U64 occupancies[4096];
        U64 attacks[4096];
        U64 used[4096];
        for (int i = 0; i < (1 << n); i++) {
            occupancies[i] = set_occupancy(i, n, mask);
            attacks[i] = is_bishop ? bishop_attack(sq, occupancies[i]) : rook_attack(sq, occupancies[i]);
        }
        for (int k = 0; k < 100000000; k++) {
            U64 magic = random_u64();
            if (popcount((mask * magic) & 0xFF00000000000000ULL) < 6) continue;
            std::memset(used, 0, sizeof(used));
            int i, fail = 0;
            for (i = 0; i < (1 << n); i++) {
                int magic_index = (int)((occupancies[i] * magic) >> (64 - m));
                if (used[magic_index] == 0) used[magic_index] = attacks[i];
                else if (used[magic_index] != attacks[i]) { fail = 1; break; }
            }
            if (!fail) return magic;
        }
        return 0ULL;
    }

    static const U64 BishopMagicsConst[64] = {
        0x04c4380860440140ULL, 0x48022404108a0000ULL, 0x0008481040800000ULL, 0x9851040080120060ULL,
        0x8204042004148860ULL, 0x9100821042050010ULL, 0x26c082b050500008ULL, 0x000440241008040dULL,
        0x8028092044208200ULL, 0x082010010800a080ULL, 0x2022106082204018ULL, 0x2104292401004800ULL,
        0x0008440420102040ULL, 0x1608020184200030ULL, 0x9041060104024201ULL, 0x0080090082100281ULL,
        0x0021005044211820ULL, 0x01080083aa140400ULL, 0x100e060400a20200ULL, 0x1000800802004008ULL,
        0x000100082008110aULL, 0x0802020040500400ULL, 0x0004022284012840ULL, 0x0000400e02125100ULL,
        0x00a044402a480802ULL, 0x1030111048190100ULL, 0x80a8040028404204ULL, 0x1f42080004004208ULL,
        0x1084040088410044ULL, 0x0810004014090800ULL, 0x4801140482020140ULL, 0x5000820002220220ULL,
        0x200402a120c00400ULL, 0x8802100400021883ULL, 0x24d4482200101400ULL, 0x0004080800120a00ULL,
        0x4000404040240100ULL, 0x0820080041008054ULL, 0x21042122000c0082ULL, 0x0082088108402400ULL,
        0x0002080240840800ULL, 0x0004009230040800ULL, 0x0901209150000800ULL, 0xa204002018004104ULL,
        0x840244100c004080ULL, 0x10ea600810804308ULL, 0x40080a0444081240ULL, 0x0088012102050020ULL,
        0x0040413028210000ULL, 0x0100208210108080ULL, 0x8012090c01040002ULL, 0x0020011884040246ULL,
        0x0004042004240920ULL, 0x0220308230850000ULL, 0x1008603144050030ULL, 0x2204013801050000ULL,
        0x0000410821012000ULL, 0x8004002492082012ULL, 0x0004500880484808ULL, 0x8420500000420200ULL,
        0x0000040085208204ULL, 0x0054080408504900ULL, 0x0239a00821012404ULL, 0x01400404009a1011ULL
    };
    static const U64 RookMagicsConst[64] = {
        0x8080102040008000ULL, 0x5440041000200048ULL, 0x008020008010000aULL, 0x0200084200100420ULL,
        0x0200081020040200ULL, 0x0600019002002824ULL, 0x040050811008020cULL, 0x0100004881000126ULL,
        0x0005800440008020ULL, 0x2882002042090880ULL, 0x0002802000801004ULL, 0x0240808010000800ULL,
        0x4480800800040082ULL, 0x0408808004000200ULL, 0x00ba0004a8020001ULL, 0x1106000042040091ULL,
        0x0020208010400080ULL, 0x0022060045028020ULL, 0x0020008020100080ULL, 0x0202020008102041ULL,
        0x0c50808008000400ULL, 0x0002010100080400ULL, 0x0080040048010210ULL, 0x400006000100a444ULL,
        0x483424818008400aULL, 0x8840008080200040ULL, 0x0800100080802000ULL, 0x0440100080800800ULL,
        0x4000080080040080ULL, 0x9124040080020080ULL, 0x0089000300040e00ULL, 0x080001020020488cULL,
        0x9040002040800080ULL, 0x80d0002001400242ULL, 0x0000401901002002ULL, 0x8041011005002008ULL,
        0x4000802802800401ULL, 0x9000800400800200ULL, 0x0000b00204000918ULL, 0x3c48108106001844ULL,
        0x0000804000208000ULL, 0xd00050042002c000ULL, 0x1820020400101000ULL, 0x0103002010050008ULL,
        0x8000080100050010ULL, 0x0010904004080120ULL, 0x4400023001140018ULL, 0x0000184084020009ULL,
        0x6c80004000200240ULL, 0x2004803042010200ULL, 0x0480401100200100ULL, 0x800a006009c01200ULL,
        0x0009000408001300ULL, 0x4002000409100200ULL, 0x4060020108500400ULL, 0x001018408c010200ULL,
        0x0040201049008001ULL, 0x0000802011004206ULL, 0x410180a108c01202ULL, 0x0831002004081001ULL,
        0x2003000800021005ULL, 0x80010002040008c1ULL, 0x0208008122081004ULL, 0x4000008844002102ULL
    };

    void init() {
        std::size_t offset = 0;
        for (int sq = 0; sq < 64; sq++) {
            BishopMasks[sq] = bishop_mask(sq);
            RookMasks[sq] = rook_mask(sq);
            int b_bits = popcount(BishopMasks[sq]);
            int r_bits = popcount(RookMasks[sq]);
            BishopShifts[sq] = 64 - b_bits;
            RookShifts[sq] = 64 - r_bits;

            BishopMagics[sq] = BishopMagicsConst[sq];
            RookMagics[sq] = RookMagicsConst[sq];

            BishopAttackPtr[sq] = &AttackTable[offset];
            for (int i = 0; i < (1 << b_bits); i++) {
                U64 occ = set_occupancy(i, b_bits, BishopMasks[sq]);
                int magic_index = (occ * BishopMagics[sq]) >> BishopShifts[sq];
                BishopAttackPtr[sq][magic_index] = bishop_attack(sq, occ);
            }
            offset += (1ULL << b_bits);

            RookAttackPtr[sq] = &AttackTable[offset];
            for (int i = 0; i < (1 << r_bits); i++) {
                U64 occ = set_occupancy(i, r_bits, RookMasks[sq]);
                int magic_index = (occ * RookMagics[sq]) >> RookShifts[sq];
                RookAttackPtr[sq][magic_index] = rook_attack(sq, occ);
            }
            offset += (1ULL << r_bits);
        }
    }
}
