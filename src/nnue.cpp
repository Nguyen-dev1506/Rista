#include "nnue.h"
#include "board.h"
#include "types.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cstring>
#include <bit>

// ============================================================================
// Bo doc / suy dien NNUE cho mang do nnue-pytorch (HalfKAv2_hm) sinh ra.
//
// Layout cua file da do truc tiep tren 3 ban mang x 8 bucket (khop 24/24),
// va tu xac nhan bang hash trong chinh header:
//     ft_hash     = hash(HalfKAv2_hm) ^ (HalfDim*2)   -> HalfDim = 1024
//     header_hash = fc_hash ^ ft_hash                 -> khop chinh xac
//
//   header : version(4) hash(4) desc_len(4) desc
//   FT     : ft_hash(4) | bias[1024] | weight[22528][1024] | psqt[22528][8]
//            ca BA tensor deu duoc nen LEB128 (magic "COMPRESSED_LEB128")
//   FC     : 8 bucket, moi bucket 35208 byte:
//              +0      fc_hash        4
//              +4      L1 bias        32 x int32
//              +132    L1 weight      32 x 1024 int8     (1024 -> 32)
//              +32900  L2 bias        32 x int32
//              +33028  L2 weight      32 x 64   int8     (64 -> 32)
//              +35076  out bias       1  x int32
//              +35080  out weight     128 int8           (128 -> 1)
// ============================================================================

namespace NNUE {

    static bool g_loaded = false;

    constexpr int HALF   = FEATURE_TRANSFORMER_HALFDIM;  // 1024
    constexpr int FT_IN  = 22528;                        // so dac trung HalfKAv2_hm
    constexpr int NB     = PSQT_BUCKETS;                 // 8 layer stack
    constexpr int L1_OUT = 32;
    constexpr int L2_IN  = 64;                           // = L1_OUT * 2 (sqr-crelu ++ crelu)
    constexpr int L2_OUT = 32;
    constexpr int L3_IN  = 128; // L1_OUT*2 + L2_OUT*2

    constexpr int WeightScaleBits = 6;
    constexpr int OutputScale     = 16;
    // Dau ra cua mang o don vi noi bo Stockfish (1 tot ~ 208). Rista dung
    // centipawn, nen quy doi lai. Da kiem chung: hon 1 tot ~ 191, xe ~ 1490.
    constexpr int NNUE_PAWN = 208;

    // BUCKET_TAIL_UNUSED was incorrect, weights are actually 128 length.

    static std::vector<int16_t> ft_weights;   // [22528][1024]
    static std::vector<int16_t> ft_biases;    // [1024]
    static std::vector<int32_t> psqt_weights; // [22528][8]

    static int32_t l1_b[NB][L1_OUT];
    static int8_t  l1_w[NB][L1_OUT * HALF];
    static int32_t l2_b[NB][L2_OUT];
    static int8_t  l2_w[NB][L2_OUT * L2_IN];
    static int32_t out_b[NB];
    static int8_t  out_w[NB][L3_IN];

    const int KingBuckets[64] = {
      -1, -1, -1, -1,  0,  1,  2,  3,
      -1, -1, -1, -1,  4,  5,  6,  7,
      -1, -1, -1, -1,  8,  9, 10, 11,
      -1, -1, -1, -1, 12, 13, 14, 15,
      -1, -1, -1, -1, 16, 17, 18, 19,
      -1, -1, -1, -1, 20, 21, 22, 23,
      -1, -1, -1, -1, 24, 25, 26, 27,
      -1, -1, -1, -1, 28, 29, 30, 31
    };

    static inline int orient(int is_white_pov, int sq, int ksq) {
        int kfile = ksq % 8;
        return (7 * (kfile < 4)) ^ (56 * (!is_white_pov)) ^ sq;
    }

    static inline int halfka_idx(int is_white_pov, int king_sq, int sq, int pt, int color) {
        // CAN THAN: Rista dung WHITE=0/BLACK=1, con nnue-pytorch dung
        // chess.WHITE=True. `color != is_white_pov` truc tiep se DAO NGUOC
        // bit ta/dich, va vi the lam hong ca luat gop Vua (p_idx==11 -> 10).
        int p_idx = pt * 2 + (color != (is_white_pov ? WHITE : BLACK));
        if (p_idx == 10) return -1; // Friendly king is omitted
        if (p_idx == 11) p_idx = 10;
        int o_ksq = orient(is_white_pov, king_sq, king_sq);
        return orient(is_white_pov, sq, king_sq) + p_idx * 64 + KingBuckets[o_ksq] * 704;
    }

    // ---- doc tensor: tu nhan biet LEB128 hay thuan (raw) -------------------
    template<typename T>
    static bool read_leb128(std::istream& st, T* out, std::size_t count) {
        std::uint32_t nbytes = 0;
        st.read(reinterpret_cast<char*>(&nbytes), 4);
        if (!st) return false;
        std::vector<std::uint8_t> buf(nbytes);
        st.read(reinterpret_cast<char*>(buf.data()), nbytes);
        if (!st) return false;

        constexpr std::size_t BITS = sizeof(T) * 8;
        std::size_t p = 0;
        for (std::size_t i = 0; i < count; ++i) {
            std::int64_t result = 0;
            std::size_t shift = 0;
            std::uint8_t byte = 0;
            do {
                if (p >= nbytes) return false;
                byte = buf[p++];
                result |= static_cast<std::int64_t>(byte & 0x7f) << shift;
                shift += 7;
            } while ((byte & 0x80) && shift < BITS);
            if (shift < BITS && (byte & 0x40))
                result |= -static_cast<std::int64_t>(1) << shift;
            out[i] = static_cast<T>(result);
        }
        return p == nbytes;
    }

    template<typename T>
    static bool read_tensor(std::istream& st, T* out, std::size_t count) {
        char magic[17];
        st.read(magic, 17);
        if (!st) return false;
        if (std::strncmp(magic, "COMPRESSED_LEB128", 17) == 0)
            return read_leb128<T>(st, out, count);
        st.seekg(-17, std::ios_base::cur);
        st.read(reinterpret_cast<char*>(out), count * sizeof(T));
        return static_cast<bool>(st);
    }

    bool init(const std::string& filename) {
        g_loaded = false;
        std::ifstream file(filename, std::ios::binary);
        if (!file) {
            std::cout << "info string NNUE: khong mo duoc " << filename << std::endl;
            return false;
        }

        std::uint32_t version = 0, hash = 0, desc_len = 0;
        file.read(reinterpret_cast<char*>(&version), 4);
        file.read(reinterpret_cast<char*>(&hash), 4);
        file.read(reinterpret_cast<char*>(&desc_len), 4);
        if (!file || desc_len > (1u << 20)) {
            std::cout << "info string NNUE: header hong" << std::endl;
            return false;
        }
        file.seekg(desc_len, std::ios_base::cur);

        std::uint32_t ft_hash = 0;
        file.read(reinterpret_cast<char*>(&ft_hash), 4);

        ft_biases.assign(HALF, 0);
        ft_weights.assign(static_cast<std::size_t>(FT_IN) * HALF, 0);
        psqt_weights.assign(static_cast<std::size_t>(FT_IN) * NB, 0);

        if (!read_tensor<int16_t>(file, ft_biases.data(), HALF)
         || !read_tensor<int16_t>(file, ft_weights.data(), static_cast<std::size_t>(FT_IN) * HALF)
         || !read_tensor<int32_t>(file, psqt_weights.data(), static_cast<std::size_t>(FT_IN) * NB)) {
            std::cout << "info string NNUE: doc feature transformer that bai" << std::endl;
            return false;
        }

        for (int b = 0; b < NB; ++b) {
            std::uint32_t fc_hash = 0;
            file.read(reinterpret_cast<char*>(&fc_hash), 4);
            if (!read_tensor<int32_t>(file, l1_b[b],  L1_OUT)
             || !read_tensor<int8_t> (file, l1_w[b],  L1_OUT * HALF)
             || !read_tensor<int32_t>(file, l2_b[b],  L2_OUT)
             || !read_tensor<int8_t> (file, l2_w[b],  L2_OUT * L2_IN)
             || !read_tensor<int32_t>(file, &out_b[b], 1)
             || !read_tensor<int8_t> (file, out_w[b], L3_IN)) {
                std::cout << "info string NNUE: doc bucket " << b << " that bai" << std::endl;
                return false;
            }
        }

        // Kiem tra da doc dung den het file (khong lech byte nao)
        std::streampos pos = file.tellg();
        file.seekg(0, std::ios_base::end);
        std::streampos end = file.tellg();
        if (!file || pos != end) {
            std::cout << "info string NNUE: lech byte -- dung o " << pos
                      << " nhung file dai " << end << std::endl;
            return false;
        }

        g_loaded = true;
        std::cout << "info string NNUE loaded: " << filename
                  << " (HalfDim=" << HALF << ", " << NB << " buckets)" << std::endl;
        return true;
    }

    bool is_loaded() { return g_loaded; }

    void refresh_accumulator(const Board& board, Accumulator& accum) {
        if (!g_loaded) return;

        for (int i = 0; i < HALF; ++i) { accum.w[i] = ft_biases[i]; accum.b[i] = ft_biases[i]; }
        for (int i = 0; i < NB; ++i)   { accum.pw[i] = 0;           accum.pb[i] = 0; }

        int w_ksq = std::countr_zero(board.pieces[W_KING]);
        int b_ksq = std::countr_zero(board.pieces[B_KING]);

        for (int c = WHITE; c <= BLACK; ++c) {
            for (int pt = PAWN; pt <= KING; ++pt) {
                U64 bb = board.pieces[(c == WHITE) ? pt : pt + 6];
                while (bb) {
                    int sq = std::countr_zero(bb);
                    bb &= bb - 1;

                    int iw = halfka_idx(1, w_ksq, sq, pt, c);
                    int ib = halfka_idx(0, b_ksq, sq, pt, c);
                    // pt==KING gives -1 on the side whose OWN king this is
                    // (halfka_idx omits the friendly king by design) -- each
                    // perspective must be skipped independently, not both,
                    // since the other perspective still sees it as the
                    // enemy king and needs a valid feature index.
                    if (iw >= 0) {
                        const int16_t* ww = &ft_weights[static_cast<std::size_t>(iw) * HALF];
                        const int32_t* pw = &psqt_weights[static_cast<std::size_t>(iw) * NB];
                        for (int i = 0; i < HALF; ++i) accum.w[i] += ww[i];
                        for (int i = 0; i < NB; ++i)   accum.pw[i] += pw[i];
                    }
                    if (ib >= 0) {
                        const int16_t* wb = &ft_weights[static_cast<std::size_t>(ib) * HALF];
                        const int32_t* pb = &psqt_weights[static_cast<std::size_t>(ib) * NB];
                        for (int i = 0; i < HALF; ++i) accum.b[i] += wb[i];
                        for (int i = 0; i < NB; ++i)   accum.pb[i] += pb[i];
                    }
                }
            }
        }
    }

    void update_accumulator_piece(Accumulator& accum, Square w_ksq, Square b_ksq, Square sq, Piece pt, bool is_add) {
        if (!g_loaded || pt == EMPTY_PIECE) return;

        int color = piece_color(pt);
        int piece_type = pt % 6;

        int iw = halfka_idx(1, w_ksq, sq, piece_type, color);
        int ib = halfka_idx(0, b_ksq, sq, piece_type, color);
        // Luoi an toan: chi so ra ngoai [0,22528) nghia la o Vua khong hop le
        // (vi du bitboard Vua rong -> countr_zero tra 64). Khong duoc doc tiep,
        // vi ft_weights[iw*1024] se tro ra ngoai vung 46 MB.
        if (iw < 0 || iw >= FT_IN || ib < 0 || ib >= FT_IN) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::cout << "info string NNUE: chi so dac trung ngoai bien"
                          << " (wk=" << (int)w_ksq << " bk=" << (int)b_ksq
                          << " sq=" << (int)sq << " pc=" << (int)pt << ")" << std::endl;
            }
            return;
        }
        const int16_t* ww = &ft_weights[static_cast<std::size_t>(iw) * HALF];
        const int16_t* wb = &ft_weights[static_cast<std::size_t>(ib) * HALF];
        const int32_t* pw = &psqt_weights[static_cast<std::size_t>(iw) * NB];
        const int32_t* pb = &psqt_weights[static_cast<std::size_t>(ib) * NB];

        if (is_add) {
            for (int i = 0; i < HALF; ++i) { accum.w[i] += ww[i]; accum.b[i] += wb[i]; }
            for (int i = 0; i < NB; ++i)   { accum.pw[i] += pw[i]; accum.pb[i] += pb[i]; }
        } else {
            for (int i = 0; i < HALF; ++i) { accum.w[i] -= ww[i]; accum.b[i] -= wb[i]; }
            for (int i = 0; i < NB; ++i)   { accum.pw[i] -= pw[i]; accum.pb[i] -= pb[i]; }
        }
    }

    int evaluate(const Board& board, const Accumulator& accum) {
        if (!g_loaded) return 0;

        int n_pieces = 0;
        for (int i = 0; i < 12; ++i) n_pieces += std::popcount(board.pieces[i]);
        int bucket = std::clamp((n_pieces - 1) / 4, 0, NB - 1);

        const bool white = (board.side_to_move == WHITE);
        const int16_t* acc[2]  = { white ? accum.w  : accum.b,  white ? accum.b  : accum.w  };
        const int32_t* pacc[2] = { white ? accum.pw : accum.pb, white ? accum.pb : accum.pw };

        // Feature transformer: nhan doi mot cua tung cap, 2 goc nhin -> 1024 gia tri
        std::uint8_t x[HALF];
        for (int p = 0; p < 2; ++p) {
            const int off = (HALF / 2) * p;
            for (int j = 0; j < HALF / 2; ++j) {
                int s0 = std::clamp<int>(acc[p][j],            0, 127 * 2);
                int s1 = std::clamp<int>(acc[p][j + HALF / 2], 0, 127 * 2);
                x[off + j] = static_cast<std::uint8_t>(unsigned(s0 * s1) / 512);
            }
        }

        // fc_0 : 1024 -> 32
        std::int32_t o0[L1_OUT];
        for (int o = 0; o < L1_OUT; ++o) {
            const int8_t* w = &l1_w[bucket][o * HALF];
            std::int32_t s = l1_b[bucket][o];
            for (int i = 0; i < HALF; ++i) s += w[i] * x[i];
            o0[o] = s;
        }

        // sqr-clipped-relu (32) noi voi clipped-relu (32) -> 64
        std::uint8_t a0[L2_IN];
        for (int i = 0; i < L1_OUT; ++i) {
            std::int32_t act = std::clamp(o0[i] >> WeightScaleBits, 0, 127);
            a0[i]          = static_cast<std::uint8_t>((act * act) / 128);
            a0[L1_OUT + i] = static_cast<std::uint8_t>(act);
        }

        // fc_1 : 64 -> 32
        std::int32_t o1[L2_OUT];
        for (int o = 0; o < L2_OUT; ++o) {
            const int8_t* w = &l2_w[bucket][o * L2_IN];
            std::int32_t s = l2_b[bucket][o];
            for (int i = 0; i < L2_IN; ++i) s += w[i] * a0[i];
            o1[o] = s;
        }

        // L3_IN is 128 (L1_OUT*2 + L2_OUT*2). Concat a0 and a1.
        std::uint8_t l3_input[L3_IN];
        for (int i = 0; i < L2_IN; ++i) l3_input[i] = a0[i];
        
        for (int i = 0; i < L2_OUT; ++i) {
            std::int32_t act = std::clamp(o1[i] >> WeightScaleBits, 0, 127);
            l3_input[L2_IN + i]          = static_cast<std::uint8_t>((act * act) / 128);
            l3_input[L2_IN + L2_OUT + i] = static_cast<std::uint8_t>(act);
        }

        // fc_2 : 128 -> 1
        std::int32_t o2 = out_b[bucket];
        for (int i = 0; i < L3_IN; ++i) o2 += out_w[bucket][i] * l3_input[i];

        // Skip connection from L1 pre-activation, brought into the same
        // WeightScaleBits-shifted unit space as a0/l3_input (everything
        // else downstream of o0 is shifted before use -- this must match,
        // otherwise this term is ~64x too large and swamps the real output).
        o2 += (o0[L1_OUT - 2] >> WeightScaleBits) - (o0[L1_OUT - 1] >> WeightScaleBits);

        std::int32_t psqt = (pacc[0][bucket] - pacc[1][bucket]) / 2;
        std::int32_t v = (psqt + o2) / OutputScale;

        return v * 100 / NNUE_PAWN;   // don vi noi bo mang -> centipawn cua Rista
    }
}
