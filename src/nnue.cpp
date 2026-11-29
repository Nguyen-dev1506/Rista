#include "nnue.h"
#include "board.h"
#include "types.h"
#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <iostream>

namespace NNUE {

    static bool     g_loaded     = false;
    static bool     g_use_nnue   = true;
    static uint32_t g_generation = 1;

    alignas(64) static int16_t l0w[INPUT_SIZE * HIDDEN_SIZE];
    alignas(64) static int16_t l0b[HIDDEN_SIZE];
    alignas(64) static int16_t l1w[NUM_BUCKETS * HIDDEN_SIZE * 2];
    alignas(64) static int16_t l1b[NUM_BUCKETS] = {};

    static constexpr std::size_t RAW_NET_BYTES =
        sizeof(l0w) + sizeof(l0b) + sizeof(l1w) + sizeof(l1b); // 803856 bytes

    static inline int feature_idx(Color perspective, Color pc, PieceType pt, Square sq) {
        int color_offset = (pc == perspective) ? 0 : 384;
        int sq_p = (perspective == WHITE) ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56);
        return color_offset + static_cast<int>(pt) * 64 + sq_p;
    }

    bool init_memory(const void* data, std::size_t size, const char* label) {
        if (!data || size < RAW_NET_BYTES) {
            std::cout << "info string NNUE: data too small (" << size << " bytes, expected >= "
                      << RAW_NET_BYTES << ")" << std::endl;
            return false;
        }

        const char* ptr = static_cast<const char*>(data);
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
                  << " (768->" << HIDDEN_SIZE << "x2->" << NUM_BUCKETS << " SCReLU)" << std::endl;
        return true;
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
        ".incbin \"rista_512_b8.nnue\"\n"
        ".globl g_embedded_nnue_end\n"
        "g_embedded_nnue_end:\n"
        ".text\n"
    );

    bool init_embedded() {
        std::size_t size = static_cast<std::size_t>(g_embedded_nnue_end - g_embedded_nnue_start);
        return init_memory(g_embedded_nnue_start, size, "<embedded rista_512_b8.nnue>");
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
        if (size < static_cast<std::streamsize>(RAW_NET_BYTES)) {
            std::cout << "info string NNUE: file too small (" << size << " bytes, expected >= "
                      << RAW_NET_BYTES << ")" << std::endl;
            return false;
        }
        file.seekg(0, std::ios::beg);

        if (!file.read(reinterpret_cast<char*>(l0w), sizeof(l0w)) ||
            !file.read(reinterpret_cast<char*>(l0b), sizeof(l0b)) ||
            !file.read(reinterpret_cast<char*>(l1w), sizeof(l1w)) ||
            !file.read(reinterpret_cast<char*>(l1b), sizeof(l1b))) {
            std::cout << "info string NNUE: failed to read weights from " << filename << std::endl;
            return false;
        }

        g_loaded = true;
        g_generation++;
        std::cout << "info string NNUE loaded: " << filename
                  << " (768->" << HIDDEN_SIZE << "x2->" << NUM_BUCKETS << " SCReLU)" << std::endl;
        return true;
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

    void refresh_accumulator(const Board& board, Accumulator& accum) {
        if (!g_loaded) return;

        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(accum.w + i), b);
            _mm256_store_si256(reinterpret_cast<__m256i*>(accum.b + i), b);
        }

        for (int c = WHITE; c <= BLACK; ++c) {
            Color col = static_cast<Color>(c);
            for (int pt = PAWN; pt <= KING; ++pt) {
                PieceType ptype = static_cast<PieceType>(pt);
                U64 bb = board.pieces[(c == WHITE) ? pt : pt + 6];
                while (bb) {
                    Square sq = static_cast<Square>(std::countr_zero(bb));
                    bb &= bb - 1;

                    int iw = feature_idx(WHITE, col, ptype, sq);
                    int ib = feature_idx(BLACK, col, ptype, sq);
                    add_feature(accum.w, &l0w[static_cast<std::size_t>(iw) * HIDDEN_SIZE]);
                    add_feature(accum.b, &l0w[static_cast<std::size_t>(ib) * HIDDEN_SIZE]);
                }
            }
        }
        accum.gen = g_generation;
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
            std::memcpy(dst, src, HIDDEN_SIZE * sizeof(int16_t));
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

    void apply_dirty(const Accumulator& src, Accumulator& dst, const DirtyPiece& dirty) {
        const int16_t* w_adds[2]{};
        const int16_t* b_adds[2]{};
        const int16_t* w_subs[2]{};
        const int16_t* b_subs[2]{};

        for (int i = 0; i < dirty.num_add; ++i) {
            Piece pc = static_cast<Piece>(dirty.add[i].pc);
            Square sq = static_cast<Square>(dirty.add[i].sq);
            Color c = piece_color(pc);
            PieceType pt = piece_type(pc);
            w_adds[i] = &l0w[static_cast<std::size_t>(feature_idx(WHITE, c, pt, sq)) * HIDDEN_SIZE];
            b_adds[i] = &l0w[static_cast<std::size_t>(feature_idx(BLACK, c, pt, sq)) * HIDDEN_SIZE];
        }

        for (int i = 0; i < dirty.num_sub; ++i) {
            Piece pc = static_cast<Piece>(dirty.sub[i].pc);
            Square sq = static_cast<Square>(dirty.sub[i].sq);
            Color c = piece_color(pc);
            PieceType pt = piece_type(pc);
            w_subs[i] = &l0w[static_cast<std::size_t>(feature_idx(WHITE, c, pt, sq)) * HIDDEN_SIZE];
            b_subs[i] = &l0w[static_cast<std::size_t>(feature_idx(BLACK, c, pt, sq)) * HIDDEN_SIZE];
        }

        update_perspective(src.w, dst.w, w_adds, dirty.num_add, w_subs, dirty.num_sub);
        update_perspective(src.b, dst.b, b_adds, dirty.num_add, b_subs, dirty.num_sub);
        dst.gen = g_generation;
    }

    int evaluate(const Board& board, const Accumulator& accum) {
        if (!g_loaded) return 0;

        int piece_count = std::popcount(board.occ());
        int bucket = std::clamp((piece_count - 2) / 4, 0, NUM_BUCKETS - 1);
        const int16_t* bucket_l1w = &l1w[static_cast<std::size_t>(bucket) * (2 * HIDDEN_SIZE)];

        const int16_t* stm = (board.side_to_move == WHITE) ? accum.w : accum.b;
        const int16_t* ntm = (board.side_to_move == WHITE) ? accum.b : accum.w;

        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa   = _mm256_set1_epi16(QA);
        __m256i sum_vec    = _mm256_setzero_si256();

        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i a  = _mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i));
            a          = _mm256_max_epi16(zero, _mm256_min_epi16(a, qa));
            __m256i w  = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + i));
            __m256i aw = _mm256_mullo_epi16(a, w);
            sum_vec    = _mm256_add_epi32(sum_vec, _mm256_madd_epi16(aw, a));
        }

        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i a  = _mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i));
            a          = _mm256_max_epi16(zero, _mm256_min_epi16(a, qa));
            __m256i w  = _mm256_load_si256(reinterpret_cast<const __m256i*>(bucket_l1w + HIDDEN_SIZE + i));
            __m256i aw = _mm256_mullo_epi16(a, w);
            sum_vec    = _mm256_add_epi32(sum_vec, _mm256_madd_epi16(aw, a));
        }

        __m128i lo = _mm256_castsi256_si128(sum_vec);
        __m128i hi = _mm256_extracti128_si256(sum_vec, 1);
        __m128i s  = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        int32_t sum = _mm_cvtsi128_si32(s);

        int32_t eval = ((sum / QA + static_cast<int32_t>(l1b[bucket])) * EVAL_SCALE) / (QA * QB);
        return static_cast<int>(eval);
    }

} // namespace NNUE
