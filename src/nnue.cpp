#include "nnue.h"
#include "board.h"
#include "types.h"
#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace NNUE {

    enum class NetFormat {
        NONE,
        V5,
        V9
    };

    static bool      g_loaded     = false;
    static bool      g_use_nnue   = true;
    static uint32_t  g_generation = 1;
    static NetFormat g_format     = NetFormat::NONE;

    // Shared L0 storage: V5 uses stride 768, V9 uses stride 512.
    alignas(64) static int16_t l0w[FEATURE_SIZE * HIDDEN_SIZE];
    alignas(64) static int16_t l0b[HIDDEN_SIZE];

    // Legacy v5 head weights
    alignas(64) static int16_t l1w[NUM_BUCKETS * HIDDEN_SIZE * 2];
    alignas(64) static int16_t l1b[NUM_BUCKETS] = {};

    // Deep V9 head weights
    // v9_l1w packed as [bucket][in_chunk_128][out_16][4]
    alignas(64) static int8_t v9_l1w[NUM_BUCKETS * (V9_L1_IN / 4) * V9_L1_OUT * 4];
    alignas(64) static float  v9_l1b[NUM_BUCKETS * V9_L1_OUT];
    // v9_l2w transposed at load to [bucket][in_32][out_32]
    alignas(64) static float  v9_l2w[NUM_BUCKETS * V9_L2_IN * V9_L2_OUT];
    alignas(64) static float  v9_l2b[NUM_BUCKETS * V9_L2_OUT];
    alignas(64) static float  v9_l3w[NUM_BUCKETS * V9_L2_OUT];
    alignas(64) static float  v9_l3b[NUM_BUCKETS];
    static float              v9_header_scale  = V9_DEFAULT_NETWORK_SCALE;
    static int                v9_scale_override = static_cast<int>(V9_DEFAULT_NETWORK_SCALE);
    static float              v9_network_scale = V9_DEFAULT_NETWORK_SCALE;

    static constexpr std::size_t V5_NET_BYTES =
        sizeof(l0w) + sizeof(l0b) + sizeof(l1w) + sizeof(l1b); // 9,463,312 bytes

    static constexpr char V9_MAGIC[8] = {'R', 'S', 'T', 'N', 'N', 'V', '9', '\0'};

    struct V9Header {
        char     magic[8];
        uint32_t version;
        uint32_t num_input_buckets;
        uint32_t ft_size;
        uint32_t l1_out;
        uint32_t l2_out;
        uint32_t num_output_buckets;
        uint32_t qa;
        uint32_t q_l1;
        float    network_scale;
        uint32_t crc32;
        uint8_t  reserved[16];
    };
    static_assert(sizeof(V9Header) == 64, "V9Header must be 64 bytes");

    static constexpr std::size_t V9_L0W_BYTES =
        static_cast<std::size_t>(FEATURE_SIZE) * V9_FT_SIZE * sizeof(int16_t);
    static constexpr std::size_t V9_L0B_BYTES =
        static_cast<std::size_t>(V9_FT_SIZE) * sizeof(int16_t);
    static constexpr std::size_t V9_L1W_BYTES =
        static_cast<std::size_t>(NUM_BUCKETS) * V9_L1_IN * V9_L1_OUT * sizeof(int8_t);
    static constexpr std::size_t V9_L1B_BYTES =
        static_cast<std::size_t>(NUM_BUCKETS) * V9_L1_OUT * sizeof(float);
    static constexpr std::size_t V9_L2W_BYTES =
        static_cast<std::size_t>(NUM_BUCKETS) * V9_L2_OUT * V9_L2_IN * sizeof(float);
    static constexpr std::size_t V9_L2B_BYTES =
        static_cast<std::size_t>(NUM_BUCKETS) * V9_L2_OUT * sizeof(float);
    static constexpr std::size_t V9_L3W_BYTES =
        static_cast<std::size_t>(NUM_BUCKETS) * V9_L2_OUT * sizeof(float);
    static constexpr std::size_t V9_L3B_BYTES =
        static_cast<std::size_t>(NUM_BUCKETS) * sizeof(float);

    static constexpr std::size_t V9_PAYLOAD_BYTES =
        V9_L0W_BYTES + V9_L0B_BYTES + V9_L1W_BYTES + V9_L1B_BYTES +
        V9_L2W_BYTES + V9_L2B_BYTES + V9_L3W_BYTES + V9_L3B_BYTES; // 6,393,376 bytes
    static constexpr std::size_t V9_TOTAL_BYTES = sizeof(V9Header) + V9_PAYLOAD_BYTES;

    static uint32_t crc32_ieee(const uint8_t* data, std::size_t len) {
        uint32_t crc = 0xFFFFFFFFu;
        for (std::size_t i = 0; i < len; ++i) {
            crc ^= data[i];
            for (int b = 0; b < 8; ++b) {
                uint32_t mask = -(crc & 1u);
                crc = (crc >> 1) ^ (0xEDB88320u & mask);
            }
        }
        return ~crc;
    }

    static inline int feature_idx(Color perspective, int bucket, int hm,
                                  Color pc, PieceType pt, Square sq) {
        int color_offset = (pc == perspective) ? 0 : 384;
        int sq_p = ((perspective == WHITE) ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56)) ^ hm;
        return bucket * INPUT_SIZE + color_offset + static_cast<int>(pt) * 64 + sq_p;
    }

    static bool load_v5_from_buffer(const char* ptr, const char* label) {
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

        g_format = NetFormat::V5;
        g_loaded = true;
        g_generation++;
        std::cout << "info string NNUE loaded: " << label
                  << " (v5: 768*" << NUM_INPUT_BUCKETS << "->" << HIDDEN_SIZE
                  << "x2->" << NUM_BUCKETS << " SCReLU)" << std::endl;
        return true;
    }

    static bool load_v9_from_buffer(const char* ptr, std::size_t size, const char* label) {
        if (size != V9_TOTAL_BYTES) {
            std::cout << "info string NNUE V9: invalid size (" << size << " bytes, expected "
                      << V9_TOTAL_BYTES << ") in " << label << std::endl;
            return false;
        }

        V9Header hdr{};
        std::memcpy(&hdr, ptr, sizeof(V9Header));

        if (hdr.version != 9 ||
            hdr.num_input_buckets != static_cast<uint32_t>(NUM_INPUT_BUCKETS) ||
            hdr.ft_size != static_cast<uint32_t>(V9_FT_SIZE) ||
            hdr.l1_out != static_cast<uint32_t>(V9_L1_OUT) ||
            hdr.l2_out != static_cast<uint32_t>(V9_L2_OUT) ||
            hdr.num_output_buckets != static_cast<uint32_t>(NUM_BUCKETS) ||
            hdr.qa != static_cast<uint32_t>(QA) ||
            hdr.q_l1 != static_cast<uint32_t>(V9_Q_L1) ||
            !(hdr.network_scale > 0.0f && std::isfinite(hdr.network_scale))) {
            std::cout << "info string NNUE V9: incompatible header fields in " << label << std::endl;
            return false;
        }

        const uint8_t* payload = reinterpret_cast<const uint8_t*>(ptr + sizeof(V9Header));
        uint32_t actual_crc = crc32_ieee(payload, V9_PAYLOAD_BYTES);
        if (actual_crc != hdr.crc32) {
            std::cout << "info string NNUE V9: CRC32 mismatch in " << label
                      << " (got 0x" << std::hex << actual_crc
                      << ", expected 0x" << hdr.crc32 << std::dec << ")" << std::endl;
            return false;
        }

        const char* p = reinterpret_cast<const char*>(payload);
        std::memcpy(l0w, p, V9_L0W_BYTES);
        p += V9_L0W_BYTES;

        std::memset(l0b, 0, sizeof(l0b));
        std::memcpy(l0b, p, V9_L0B_BYTES);
        p += V9_L0B_BYTES;

        // Pack L1 weights from file [bucket][out_16][in_512] -> [bucket][in_chunk_128][out_16][4]
        const int8_t* raw_l1w = reinterpret_cast<const int8_t*>(p);
        constexpr int n_chunks = V9_L1_IN / 4; // 128
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            const int8_t* src_b = raw_l1w + static_cast<std::size_t>(b) * V9_L1_OUT * V9_L1_IN;
            int8_t* dst_b = v9_l1w + static_cast<std::size_t>(b) * n_chunks * V9_L1_OUT * 4;
            for (int k = 0; k < n_chunks; ++k) {
                for (int o = 0; o < V9_L1_OUT; ++o) {
                    for (int m = 0; m < 4; ++m) {
                        int in_idx = k * 4 + m;
                        dst_b[(k * V9_L1_OUT + o) * 4 + m] = src_b[o * V9_L1_IN + in_idx];
                    }
                }
            }
        }
        p += V9_L1W_BYTES;

        std::memcpy(v9_l1b, p, V9_L1B_BYTES);
        p += V9_L1B_BYTES;

        // Transpose L2 weights from file [bucket][out_32][in_32] -> [bucket][in_32][out_32]
        const float* raw_l2w = reinterpret_cast<const float*>(p);
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            const float* src_b = raw_l2w + static_cast<std::size_t>(b) * V9_L2_OUT * V9_L2_IN;
            float* dst_b = v9_l2w + static_cast<std::size_t>(b) * V9_L2_IN * V9_L2_OUT;
            for (int o = 0; o < V9_L2_OUT; ++o) {
                for (int i = 0; i < V9_L2_IN; ++i) {
                    dst_b[i * V9_L2_OUT + o] = src_b[o * V9_L2_IN + i];
                }
            }
        }
        p += V9_L2W_BYTES;

        std::memcpy(v9_l2b, p, V9_L2B_BYTES);
        p += V9_L2B_BYTES;
        std::memcpy(v9_l3w, p, V9_L3W_BYTES);
        p += V9_L3W_BYTES;
        std::memcpy(v9_l3b, p, V9_L3B_BYTES);

        v9_header_scale = hdr.network_scale;
        v9_network_scale = (v9_scale_override > 0) ? static_cast<float>(v9_scale_override) : v9_header_scale;
        g_format = NetFormat::V9;
        g_loaded = true;
        g_generation++;

        std::cout << "info string NNUE loaded: " << label
                  << " (V9 Deep Pairwise: 768*" << NUM_INPUT_BUCKETS << "->" << V9_FT_SIZE
                  << "x2->Pairwise(" << V9_PAIRWISE_SIZE << ")->" << V9_L1_OUT
                  << "->" << V9_L2_OUT << "->" << NUM_BUCKETS
                  << ", scale=" << v9_network_scale << ")" << std::endl;
        return true;
    }

    bool init_memory(const void* data, std::size_t size, const char* label) {
        if (!data || size == 0) {
            std::cout << "info string NNUE: empty buffer in " << label << std::endl;
            return false;
        }

        const char* ptr = static_cast<const char*>(data);
        if (size >= sizeof(V9Header) && std::memcmp(ptr, V9_MAGIC, sizeof(V9_MAGIC)) == 0) {
            return load_v9_from_buffer(ptr, size, label);
        }

        if (size < V5_NET_BYTES || size > V5_NET_BYTES + 64) {
            std::cout << "info string NNUE: invalid data size (" << size << " bytes, expected "
                      << V5_NET_BYTES << ".." << (V5_NET_BYTES + 64) << " for v5 or "
                      << V9_TOTAL_BYTES << " for V9)" << std::endl;
            return false;
        }

        return load_v5_from_buffer(ptr, label);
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
        constexpr std::size_t MAX_NET_BYTES = std::max(V5_NET_BYTES + 64, V9_TOTAL_BYTES);
        if (size <= 0 || size > static_cast<std::streamsize>(MAX_NET_BYTES)) {
            std::cout << "info string NNUE: invalid file size (" << size << " bytes)" << std::endl;
            return false;
        }
        file.seekg(0, std::ios::beg);

        std::vector<char> buf(static_cast<std::size_t>(size));
        if (!file.read(buf.data(), size)) {
            std::cout << "info string NNUE: failed to read weights from " << filename << std::endl;
            return false;
        }

        return init_memory(buf.data(), buf.size(), filename.c_str());
    }

    bool is_loaded()  { return g_loaded; }
    bool is_enabled() { return g_loaded && g_use_nnue; }
    void set_enabled(bool enabled) { g_use_nnue = enabled; }
    void set_v9_scale(int scale) {
        v9_scale_override = std::clamp(scale, 0, 400);
        v9_network_scale = (v9_scale_override > 0) ? static_cast<float>(v9_scale_override) : v9_header_scale;
    }
    uint32_t current_generation() { return g_generation; }

    template <int FT>
    static void refresh_accumulator_impl(const Board& board, Accumulator& accum) {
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
                    w_ptrs[n_feat] = &l0w[static_cast<std::size_t>(iw) * FT];
                    b_ptrs[n_feat] = &l0w[static_cast<std::size_t>(ib) * FT];
                    n_feat++;
                }
            }
        }

        for (int i = 0; i < FT; i += 32) {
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

    void refresh_accumulator(const Board& board, Accumulator& accum) {
        if (!g_loaded) return;
        if (g_format == NetFormat::V9) {
            refresh_accumulator_impl<V9_FT_SIZE>(board, accum);
        } else {
            refresh_accumulator_impl<HIDDEN_SIZE>(board, accum);
        }
    }

    template <int FT>
    static void refresh_perspective_impl(const Board& board, Color perspective, FinnyTable& finny, Accumulator& accum) {
        U64 kbb = board.pieces[(perspective == WHITE) ? W_KING : B_KING];
        if (!kbb) return;
        Square ksq = static_cast<Square>(std::countr_zero(kbb));
        uint8_t bh = king_bucket_hm(perspective, ksq);
        int bucket = bh >> 1;
        int hm = (bh & 1) ? 7 : 0;

        FinnyEntry& entry = finny.entries[perspective][bh];
        if (entry.gen != g_generation) {
            std::memcpy(entry.accum, l0b, FT * sizeof(int16_t));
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
                sub_ptrs[n_sub++] = &l0w[static_cast<std::size_t>(idx) * FT];
            }

            U64 add = new_bb & diff;
            while (add) {
                Square sq = static_cast<Square>(std::countr_zero(add));
                add &= add - 1;
                int idx = feature_idx(perspective, bucket, hm, pc, pt, sq);
                add_ptrs[n_add++] = &l0w[static_cast<std::size_t>(idx) * FT];
            }

            entry.pieces[p] = new_bb;
        }

        int16_t* dst = (perspective == WHITE) ? accum.w : accum.b;
        if (n_sub == 0 && n_add == 0) {
            std::memcpy(dst, entry.accum, FT * sizeof(int16_t));
            return;
        }

        for (int i = 0; i < FT; i += 16) {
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

    void refresh_perspective(const Board& board, Color perspective, FinnyTable& finny, Accumulator& accum) {
        if (!g_loaded) return;
        if (g_format == NetFormat::V9) {
            refresh_perspective_impl<V9_FT_SIZE>(board, perspective, finny, accum);
        } else {
            refresh_perspective_impl<HIDDEN_SIZE>(board, perspective, finny, accum);
        }
    }

    template <int FT>
    static inline void update_perspective(const int16_t* src, int16_t* dst,
                                          const int16_t* const adds[2], int n_add,
                                          const int16_t* const subs[2], int n_sub) {
        if (n_sub == 1 && n_add == 1) {
            const int16_t* s0 = subs[0];
            const int16_t* a0 = adds[0];
            for (int i = 0; i < FT; i += 16) {
                __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
            }
        } else if (n_sub == 2 && n_add == 1) {
            const int16_t* s0 = subs[0];
            const int16_t* s1 = subs[1];
            const int16_t* a0 = adds[0];
            for (int i = 0; i < FT; i += 16) {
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
            for (int i = 0; i < FT; i += 16) {
                __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i)));
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
            }
        } else if (n_sub == 0 && n_add == 0) {
            if (dst != src) {
                std::memcpy(dst, src, FT * sizeof(int16_t));
            }
        } else {
            for (int i = 0; i < FT; i += 16) {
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

    template <int FT>
    static void apply_dirty_perspective_impl(Color perspective, Square king_sq,
                                             const Accumulator& src, Accumulator& dst,
                                             const DirtyPiece& dirty) {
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
            adds[i] = &l0w[static_cast<std::size_t>(feature_idx(perspective, bucket, hm, c, pt, sq)) * FT];
        }

        for (int i = 0; i < dirty.num_sub; ++i) {
            Piece pc = static_cast<Piece>(dirty.sub[i].pc);
            Square sq = static_cast<Square>(dirty.sub[i].sq);
            Color c = piece_color(pc);
            PieceType pt = piece_type(pc);
            subs[i] = &l0w[static_cast<std::size_t>(feature_idx(perspective, bucket, hm, c, pt, sq)) * FT];
        }

        const int16_t* src_ptr = (perspective == WHITE) ? src.w : src.b;
        int16_t* dst_ptr       = (perspective == WHITE) ? dst.w : dst.b;
        update_perspective<FT>(src_ptr, dst_ptr, adds, dirty.num_add, subs, dirty.num_sub);
    }

    void apply_dirty_perspective(Color perspective, Square king_sq,
                                 const Accumulator& src, Accumulator& dst,
                                 const DirtyPiece& dirty) {
        if (!g_loaded) return;
        if (g_format == NetFormat::V9) {
            apply_dirty_perspective_impl<V9_FT_SIZE>(perspective, king_sq, src, dst, dirty);
        } else {
            apply_dirty_perspective_impl<HIDDEN_SIZE>(perspective, king_sq, src, dst, dirty);
        }
    }

    static int evaluate_v5(int bucket, const int16_t* stm, const int16_t* ntm) {
        const int16_t* bucket_l1w = &l1w[static_cast<std::size_t>(bucket) * (2 * HIDDEN_SIZE)];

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

    static inline void pairwise_crelu_pack(const int16_t* half, uint8_t* out,
                                           const __m256i& zero, const __m256i& qa) {
        for (int i = 0; i < V9_PAIRWISE_SIZE; i += 32) {
            __m256i a0 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(half + i)), qa));
            __m256i b0 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(half + V9_PAIRWISE_SIZE + i)), qa));
            __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 9);

            __m256i a1 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(half + i + 16)), qa));
            __m256i b1 = _mm256_max_epi16(zero, _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(half + V9_PAIRWISE_SIZE + i + 16)), qa));
            __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, b1), 9);

            __m256i packed = _mm256_packus_epi16(p0, p1);
            packed = _mm256_permute4x64_epi64(packed, 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), packed);
        }
    }

    static int evaluate_v9(int bucket, const int16_t* stm, const int16_t* ntm) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa   = _mm256_set1_epi16(QA);

        alignas(64) uint8_t l1_in[V9_L1_IN];
        pairwise_crelu_pack(stm, l1_in, zero, qa);
        pairwise_crelu_pack(ntm, l1_in + V9_PAIRWISE_SIZE, zero, qa);

        // NNZ sparsity detection on 128 x 4-byte chunks of l1_in
        const uint32_t* l1_in32 = reinterpret_cast<const uint32_t*>(l1_in);
        uint16_t nnz_idx[V9_L1_IN / 4];
        int nnz_count = 0;
        for (int i = 0; i < V9_L1_IN / 4; i += 8) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(l1_in32 + i));
            __m256i eq = _mm256_cmpeq_epi32(v, zero);
            uint32_t mask = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(eq))) & 0xFFu;
            while (mask) {
                int bit = std::countr_zero(mask);
                mask &= mask - 1;
                nnz_idx[nnz_count++] = static_cast<uint16_t>(i + bit);
            }
        }

        // L1: 512 uint8 -> 16 int32
        const int8_t* w_l1 = v9_l1w + static_cast<std::size_t>(bucket) * (V9_L1_IN / 4) * V9_L1_OUT * 4;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
#ifndef __AVXVNNI__
        const __m256i ones16 = _mm256_set1_epi16(1);
#endif
        for (int n = 0; n < nnz_count; ++n) {
            int k = nnz_idx[n];
            __m256i u = _mm256_set1_epi32(static_cast<int32_t>(l1_in32[k]));
            const int8_t* wk = w_l1 + static_cast<std::size_t>(k) * V9_L1_OUT * 4;
            __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wk));
            __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 32));
#ifdef __AVXVNNI__
            acc0 = _mm256_dpbusd_epi32(acc0, u, w0);
            acc1 = _mm256_dpbusd_epi32(acc1, u, w1);
#else
            __m256i p0 = _mm256_maddubs_epi16(u, w0);
            __m256i p1 = _mm256_maddubs_epi16(u, w1);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones16));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones16));
#endif
        }

        // Dequantize L1 & apply Dual Activation (SCReLU + CReLU -> 32 float)
        const __m256 dequant = _mm256_set1_ps(512.0f / (float(QA) * float(QA) * float(V9_Q_L1)));
        const __m256 fzero   = _mm256_setzero_ps();
        const __m256 fone    = _mm256_set1_ps(1.0f);
        const float* b_l1    = v9_l1b + static_cast<std::size_t>(bucket) * V9_L1_OUT;

        __m256 x0 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc0), dequant), _mm256_load_ps(b_l1));
        __m256 x1 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc1), dequant), _mm256_load_ps(b_l1 + 8));
        x0 = _mm256_min_ps(fone, _mm256_max_ps(fzero, x0));
        x1 = _mm256_min_ps(fone, _mm256_max_ps(fzero, x1));

        alignas(64) float l2_in[V9_L2_IN];
        _mm256_store_ps(l2_in,      _mm256_mul_ps(x0, x0)); // SCReLU [0..7]
        _mm256_store_ps(l2_in + 8,  _mm256_mul_ps(x1, x1)); // SCReLU [8..15]
        _mm256_store_ps(l2_in + 16, x0);                    // CReLU  [16..23]
        _mm256_store_ps(l2_in + 24, x1);                    // CReLU  [24..31]

        // L2: 32 -> 32 (transposed weights [bucket][in_32][out_32])
        const float* w_l2 = v9_l2w + static_cast<std::size_t>(bucket) * V9_L2_IN * V9_L2_OUT;
        const float* b_l2 = v9_l2b + static_cast<std::size_t>(bucket) * V9_L2_OUT;
        __m256 y0 = _mm256_load_ps(b_l2);
        __m256 y1 = _mm256_load_ps(b_l2 + 8);
        __m256 y2 = _mm256_load_ps(b_l2 + 16);
        __m256 y3 = _mm256_load_ps(b_l2 + 24);

        for (int i = 0; i < V9_L2_IN; ++i) {
            __m256 v = _mm256_set1_ps(l2_in[i]);
            const float* wi = w_l2 + static_cast<std::size_t>(i) * V9_L2_OUT;
            y0 = _mm256_add_ps(y0, _mm256_mul_ps(v, _mm256_load_ps(wi)));
            y1 = _mm256_add_ps(y1, _mm256_mul_ps(v, _mm256_load_ps(wi + 8)));
            y2 = _mm256_add_ps(y2, _mm256_mul_ps(v, _mm256_load_ps(wi + 16)));
            y3 = _mm256_add_ps(y3, _mm256_mul_ps(v, _mm256_load_ps(wi + 24)));
        }

        y0 = _mm256_min_ps(fone, _mm256_max_ps(fzero, y0));
        y1 = _mm256_min_ps(fone, _mm256_max_ps(fzero, y1));
        y2 = _mm256_min_ps(fone, _mm256_max_ps(fzero, y2));
        y3 = _mm256_min_ps(fone, _mm256_max_ps(fzero, y3));

        // L3: 32 -> 1
        const float* w_l3 = v9_l3w + static_cast<std::size_t>(bucket) * V9_L2_OUT;
        __m256 z = _mm256_mul_ps(y0, _mm256_load_ps(w_l3));
        z = _mm256_add_ps(z, _mm256_mul_ps(y1, _mm256_load_ps(w_l3 + 8)));
        z = _mm256_add_ps(z, _mm256_mul_ps(y2, _mm256_load_ps(w_l3 + 16)));
        z = _mm256_add_ps(z, _mm256_mul_ps(y3, _mm256_load_ps(w_l3 + 24)));

        __m128 lo = _mm256_castps256_ps128(z);
        __m128 hi = _mm256_extractf128_ps(z, 1);
        __m128 s  = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        float out = _mm_cvtss_f32(s) + v9_l3b[bucket];

        return static_cast<int>(std::lround(out * v9_network_scale));
    }

    int evaluate(const Board& board, const Accumulator& accum) {
        if (!g_loaded) return 0;

        int piece_count = board.total_pieces;
        int bucket = std::clamp((piece_count - 2) / 4, 0, NUM_BUCKETS - 1);

        const int16_t* stm = (board.side_to_move == WHITE) ? accum.w : accum.b;
        const int16_t* ntm = (board.side_to_move == WHITE) ? accum.b : accum.w;

        if (g_format == NetFormat::V9) {
            return evaluate_v9(bucket, stm, ntm);
        }
        return evaluate_v5(bucket, stm, ntm);
    }

} // namespace NNUE
