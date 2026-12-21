#include "nnue.h"
#include "board.h"
#include "types.h"
#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace NNUE {

    static bool     g_loaded     = false;
    static bool     g_use_nnue   = true;
    static uint32_t g_generation = 1;

    alignas(64) static int16_t l0w[FEATURE_SIZE * HIDDEN_SIZE];
    alignas(64) static int16_t l0b[HIDDEN_SIZE];
    alignas(64) static int16_t l1w[NUM_BUCKETS * HIDDEN_SIZE * 2];
    alignas(64) static int16_t l1b[NUM_BUCKETS] = {};

    static constexpr std::size_t RAW_NET_BYTES =
        sizeof(l0w) + sizeof(l0b) + sizeof(l1w) + sizeof(l1b); // 9,463,312 bytes

    static inline int feature_idx(Color perspective, int bucket, int hm,
                                  Color pc, PieceType pt, Square sq) {
        int color_offset = (pc == perspective) ? 0 : 384;
        int sq_p = ((perspective == WHITE) ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56)) ^ hm;
        return bucket * INPUT_SIZE + color_offset + static_cast<int>(pt) * 64 + sq_p;
    }

    static bool load_from_buffer(const char* ptr, const char* label) {
        const int16_t* new_l1w = reinterpret_cast<const int16_t*>(ptr + sizeof(l0w) + sizeof(l0b));
        constexpr std::size_t l1w_count = sizeof(l1w) / sizeof(int16_t);
        for (std::size_t i = 0; i < l1w_count; ++i) {
            if (new_l1w[i] > 128 || new_l1w[i] < -128) {
                std::cout << "info string NNUE: weight out of range (|l1w| > 128) in " << label << std::endl;
                return false;
            }
        }

        std::memcpy(l0w, ptr, sizeof(l0w));
        ptr += sizeof(l0w);
        std::memcpy(l0b, ptr, sizeof(l0b));
        ptr += sizeof(l0b);
        std::memcpy(l1w, ptr, sizeof(l1w));
        ptr += sizeof(l1w);
        std::memcpy(l1b, ptr, sizeof(l1b));

        g_loaded = true;
        g_generation++;
        std::cout << "info string NNUE loaded: " << label
                  << " (768*" << NUM_INPUT_BUCKETS << "->" << HIDDEN_SIZE
                  << "x2->" << NUM_BUCKETS << " SCReLU)" << std::endl;
        return true;
    }

    bool init_memory(const void* data, std::size_t size, const char* label) {
        if (!data || size < RAW_NET_BYTES || size > RAW_NET_BYTES + 64) {
            std::cout << "info string NNUE: invalid data size (" << size << " bytes, expected "
                      << RAW_NET_BYTES << ".." << (RAW_NET_BYTES + 64) << ")" << std::endl;
            return false;
        }

        return load_from_buffer(static_cast<const char*>(data), label);
    }

#ifdef EMBED_NNUE
    extern "C" {
        extern const unsigned char g_embedded_nnue_start[];
        extern const unsigned char g_embedded_nnue_end[];
    }
    __asm__(
#ifdef _WIN32
        ".section .rdata,\"dr\"\n"
#else
        ".section .rodata\n"
#endif
        ".balign 64\n"
        ".globl g_embedded_nnue_start\n"
        "g_embedded_nnue_start:\n"
        ".incbin \"rista_768_k8_b8.nnue\"\n"
        ".globl g_embedded_nnue_end\n"
        "g_embedded_nnue_end:\n"
        ".text\n"
    );

    bool init_embedded() {
        std::size_t size = static_cast<std::size_t>(g_embedded_nnue_end - g_embedded_nnue_start);
        return init_memory(g_embedded_nnue_start, size, "<embedded rista_768_k8_b8.nnue>");
    }
#else
    bool init_embedded() {
        return false;
    }
#endif

    bool init(const std::string& filename) {
        std::ifstream file(filename, std::ios::binary | std::ios::ate);
        if (!file) {
            std::cout << "info string NNUE: cannot open " << filename << std::endl;
            return false;
        }

        std::streamsize size = file.tellg();
        if (size < static_cast<std::streamsize>(RAW_NET_BYTES) ||
            size > static_cast<std::streamsize>(RAW_NET_BYTES + 64)) {
            std::cout << "info string NNUE: invalid file size (" << size << " bytes, expected "
                      << RAW_NET_BYTES << ".." << (RAW_NET_BYTES + 64) << ")" << std::endl;
            return false;
        }
        file.seekg(0, std::ios::beg);

        std::vector<char> buf(RAW_NET_BYTES);
        if (!file.read(buf.data(), static_cast<std::streamsize>(RAW_NET_BYTES))) {
            std::cout << "info string NNUE: failed to read weights from " << filename << std::endl;
            return false;
        }

        return load_from_buffer(buf.data(), filename.c_str());
    }

    bool is_loaded()  { return g_loaded; }
    bool is_enabled() { return g_loaded && g_use_nnue; }
    void set_enabled(bool enabled) { g_use_nnue = enabled; }
    uint32_t current_generation() { return g_generation; }

    static inline void add_feature(int16_t* acc, const int16_t* weights) {
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
            __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, w));
        }
    }

    static inline void sub_feature(int16_t* acc, const int16_t* weights) {
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
            __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, w));
        }
    }

    void refresh_accumulator(const Board& board, Accumulator& accum) {
        if (!g_loaded) return;

        U64 wk_bb = board.pieces[W_KING];
        U64 bk_bb = board.pieces[B_KING];
        if (!wk_bb || !bk_bb) return;

        Square w_ksq = static_cast<Square>(std::countr_zero(wk_bb));
        Square b_ksq = static_cast<Square>(std::countr_zero(bk_bb));
        uint8_t w_bh = king_bucket_hm(WHITE, w_ksq);
        uint8_t b_bh = king_bucket_hm(BLACK, b_ksq);
        int w_bucket = w_bh >> 1;
        int w_hm     = (w_bh & 1) ? 7 : 0;
        int b_bucket = b_bh >> 1;
        int b_hm     = (b_bh & 1) ? 7 : 0;

        const int16_t* w_ptrs[64];
        const int16_t* b_ptrs[64];
        int n_feat = 0;

        for (int c = WHITE; c <= BLACK; ++c) {
            Color col = static_cast<Color>(c);
            for (int pt = PAWN; pt <= KING; ++pt) {
                PieceType ptype = static_cast<PieceType>(pt);
                U64 bb = board.pieces[(c == WHITE) ? pt : pt + 6];
                while (bb) {
                    Square sq = static_cast<Square>(std::countr_zero(bb));
                    bb &= bb - 1;

                    int iw = feature_idx(WHITE, w_bucket, w_hm, col, ptype, sq);
                    int ib = feature_idx(BLACK, b_bucket, b_hm, col, ptype, sq);
                    w_ptrs[n_feat] = &l0w[static_cast<std::size_t>(iw) * HIDDEN_SIZE];
                    b_ptrs[n_feat] = &l0w[static_cast<std::size_t>(ib) * HIDDEN_SIZE];
                    n_feat++;
                }
            }
        }

        for (int i = 0; i < HIDDEN_SIZE; i += 32) {
            __m256i vw0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i));
            __m256i vw1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i + 16));
            __m256i vb0 = vw0;
            __m256i vb1 = vw1;

            for (int k = 0; k < n_feat; ++k) {
                const int16_t* wp = w_ptrs[k] + i;
                const int16_t* bp = b_ptrs[k] + i;
                vw0 = _mm256_add_epi16(vw0, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp)));
                vw1 = _mm256_add_epi16(vw1, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 16)));
                vb0 = _mm256_add_epi16(vb0, _mm256_load_si256(reinterpret_cast<const __m256i*>(bp)));
                vb1 = _mm256_add_epi16(vb1, _mm256_load_si256(reinterpret_cast<const __m256i*>(bp + 16)));
            }

            _mm256_store_si256(reinterpret_cast<__m256i*>(accum.w + i), vw0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(accum.w + i + 16), vw1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(accum.b + i), vb0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(accum.b + i + 16), vb1);
        }
    }

    void refresh_perspective(const Board& board, Color perspective, FinnyTable& finny, Accumulator& accum) {
        if (!g_loaded) return;

        U64 kbb = board.pieces[(perspective == WHITE) ? W_KING : B_KING];
        if (!kbb) return;
        Square ksq = static_cast<Square>(std::countr_zero(kbb));
        uint8_t bh = king_bucket_hm(perspective, ksq);
        int bucket = bh >> 1;
        int hm = (bh & 1) ? 7 : 0;

        FinnyEntry& entry = finny.entries[perspective][bh];
        if (entry.gen != g_generation) {
            std::memcpy(entry.accum, l0b, HIDDEN_SIZE * sizeof(int16_t));
            std::memset(entry.pieces, 0, sizeof(entry.pieces));
            entry.gen = g_generation;
        }

        const int16_t* sub_ptrs[32];
        const int16_t* add_ptrs[32];
        int n_sub = 0;
        int n_add = 0;

        for (int p = 0; p < 12; ++p) {
            U64 old_bb = entry.pieces[p];
            U64 new_bb = board.pieces[p];
            U64 diff = old_bb ^ new_bb;
            if (!diff) continue;

            Color pc = piece_color(static_cast<Piece>(p));
            PieceType pt = piece_type(static_cast<Piece>(p));

            U64 rem = old_bb & diff;
            while (rem) {
                Square sq = static_cast<Square>(std::countr_zero(rem));
                rem &= rem - 1;
                int idx = feature_idx(perspective, bucket, hm, pc, pt, sq);
                sub_ptrs[n_sub++] = &l0w[static_cast<std::size_t>(idx) * HIDDEN_SIZE];
            }

            U64 add = new_bb & diff;
            while (add) {
                Square sq = static_cast<Square>(std::countr_zero(add));
                add &= add - 1;
                int idx = feature_idx(perspective, bucket, hm, pc, pt, sq);
                add_ptrs[n_add++] = &l0w[static_cast<std::size_t>(idx) * HIDDEN_SIZE];
            }

            entry.pieces[p] = new_bb;
        }

        int16_t* dst = (perspective == WHITE) ? accum.w : accum.b;
        if (n_sub == 0 && n_add == 0) {
            std::memcpy(dst, entry.accum, HIDDEN_SIZE * sizeof(int16_t));
            return;
        }

        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(entry.accum + i));
            int s = 0;
            for (; s + 4 <= n_sub; s += 4) {
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ptrs[s] + i)));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ptrs[s + 1] + i)));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ptrs[s + 2] + i)));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ptrs[s + 3] + i)));
            }
            for (; s < n_sub; ++s) {
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ptrs[s] + i)));
            }
            int a = 0;
            for (; a + 4 <= n_add; a += 4) {
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ptrs[a] + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ptrs[a + 1] + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ptrs[a + 2] + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ptrs[a + 3] + i)));
            }
            for (; a < n_add; ++a) {
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ptrs[a] + i)));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(entry.accum + i), v);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
    }

    static inline void update_perspective(const int16_t* src, int16_t* dst,
                                          const int16_t* const adds[2], int n_add,
                                          const int16_t* const subs[2], int n_sub) {
        if (n_sub == 1 && n_add == 1) {
            const int16_t* s0 = subs[0];
            const int16_t* a0 = adds[0];
            for (int i = 0; i < HIDDEN_SIZE; i += 16) {
                __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
            }
        } else if (n_sub == 2 && n_add == 1) {
            const int16_t* s0 = subs[0];
            const int16_t* s1 = subs[1];
            const int16_t* a0 = adds[0];
            for (int i = 0; i < HIDDEN_SIZE; i += 16) {
                __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i)));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
            }
        } else if (n_sub == 2 && n_add == 2) {
            const int16_t* s0 = subs[0];
            const int16_t* s1 = subs[1];
            const int16_t* a0 = adds[0];
            const int16_t* a1 = adds[1];
            for (int i = 0; i < HIDDEN_SIZE; i += 16) {
                __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i)));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
            }
        } else if (n_sub == 0 && n_add == 0) {
            if (dst != src) {
                std::memcpy(dst, src, HIDDEN_SIZE * sizeof(int16_t));
            }
        } else {
            for (int i = 0; i < HIDDEN_SIZE; i += 16) {
                __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
                for (int k = 0; k < n_sub; ++k) {
                    v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(subs[k] + i)));
                }
                for (int k = 0; k < n_add; ++k) {
                    v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(adds[k] + i)));
                }
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
            }
        }
    }

    void apply_dirty_perspective(Color perspective, Square king_sq,
                                 const Accumulator& src, Accumulator& dst,
                                 const DirtyPiece& dirty) {
        if (!g_loaded) return;

        uint8_t bh = king_bucket_hm(perspective, king_sq);
        int bucket = bh >> 1;
        int hm = (bh & 1) ? 7 : 0;

        const int16_t* adds[2]{};
        const int16_t* subs[2]{};

        for (int i = 0; i < dirty.num_add; ++i) {
            Piece pc = static_cast<Piece>(dirty.add[i].pc);
            Square sq = static_cast<Square>(dirty.add[i].sq);
            Color c = piece_color(pc);
            PieceType pt = piece_type(pc);
            adds[i] = &l0w[static_cast<std::size_t>(feature_idx(perspective, bucket, hm, c, pt, sq)) * HIDDEN_SIZE];
        }

        for (int i = 0; i < dirty.num_sub; ++i) {
            Piece pc = static_cast<Piece>(dirty.sub[i].pc);
            Square sq = static_cast<Square>(dirty.sub[i].sq);
            Color c = piece_color(pc);
            PieceType pt = piece_type(pc);
            subs[i] = &l0w[static_cast<std::size_t>(feature_idx(perspective, bucket, hm, c, pt, sq)) * HIDDEN_SIZE];
        }

        const int16_t* src_ptr = (perspective == WHITE) ? src.w : src.b;
        int16_t* dst_ptr       = (perspective == WHITE) ? dst.w : dst.b;
        update_perspective(src_ptr, dst_ptr, adds, dirty.num_add, subs, dirty.num_sub);
    }

    int evaluate(const Board& board, const Accumulator& accum) {
        if (!g_loaded) return 0;

        int piece_count = board.total_pieces;
        int bucket = std::clamp((piece_count - 2) / 4, 0, NUM_BUCKETS - 1);
        const int16_t* bucket_l1w = &l1w[static_cast<std::size_t>(bucket) * (2 * HIDDEN_SIZE)];

        const int16_t* stm = (board.side_to_move == WHITE) ? accum.w : accum.b;
        const int16_t* ntm = (board.side_to_move == WHITE) ? accum.b : accum.w;

        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa   = _mm256_set1_epi16(QA);
        __m256i sum0 = _mm256_setzero_si256();
        __m256i sum1 = _mm256_setzero_si256();
        __m256i sum2 = _mm256_setzero_si256();
        __m256i sum3 = _mm256_setzero_si256();

        for (int i = 0; i < HIDDEN_SIZE; i += 64) {
            __m256i a0 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i)), qa));
            __m256i a1 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i + 16)), qa));
            __m256i a2 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i + 32)), qa));
            __m256i a3 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i + 48)), qa));

            __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + i));
            __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + i + 16));
            __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + i + 32));
            __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + i + 48));

            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_mullo_epi16(a0, w0), a0));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_mullo_epi16(a1, w1), a1));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_mullo_epi16(a2, w2), a2));
            sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_mullo_epi16(a3, w3), a3));
        }

        for (int i = 0; i < HIDDEN_SIZE; i += 64) {
            __m256i a0 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i)), qa));
            __m256i a1 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i + 16)), qa));
            __m256i a2 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i + 32)), qa));
            __m256i a3 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i + 48)), qa));

            __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + HIDDEN_SIZE + i));
            __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + HIDDEN_SIZE + i + 16));
            __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + HIDDEN_SIZE + i + 32));
            __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + HIDDEN_SIZE + i + 48));

            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_mullo_epi16(a0, w0), a0));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_mullo_epi16(a1, w1), a1));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_mullo_epi16(a2, w2), a2));
            sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_mullo_epi16(a3, w3), a3));
        }

        __m256i sum_vec = _mm256_add_epi32(_mm256_add_epi32(sum0, sum1), _mm256_add_epi32(sum2, sum3));
        __m128i lo = _mm256_castsi256_si128(sum_vec);
        __m128i hi = _mm256_extracti128_si256(sum_vec, 1);
        __m128i s  = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        int32_t sum = _mm_cvtsi128_si32(s);

        int32_t eval = ((sum / QA + static_cast<int32_t>(l1b[bucket])) * EVAL_SCALE) / (QA * QB);
        return static_cast<int>(eval);
    }

} // namespace NNUE
