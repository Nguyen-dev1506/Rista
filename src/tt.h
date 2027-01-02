#ifndef TT_H
#define TT_H

#include "types.h"
#include <cstddef>
#include <cstdint>
#include <memory>

enum TTFlag {
    TT_EXACT,
    TT_ALPHA,
    TT_BETA
};

struct TTEntry {
    uint16_t key16;
    uint16_t move16;
    int16_t  score16;
    int16_t  eval16;
    uint8_t  depth8;       // 0 = empty, 1..128 = depth 0..127
    uint8_t  gen_pv_bound; // bits 0..1: TTFlag, bit 2: tt_pv, bits 3..7: age (0..31)
};
static_assert(sizeof(TTEntry) == 10, "TTEntry must be 10 bytes");

struct alignas(32) TTCluster {
    TTEntry entries[3];
    uint8_t padding[2];
}; // 32 bytes = half cache line, 3-way set-associative bucket (+50% density vs 64B 4-slot)
static_assert(sizeof(TTCluster) == 32, "TTCluster must be 32 bytes");

constexpr int16_t TT_NO_EVAL = -32768; // sentinel: no cached static eval for this entry
constexpr int TT_MATE_OR_TB_THRESHOLD = 27800; // normalizes both TB_WIN (28000) and MATE (30000)

class TranspositionTable {
public:
    TranspositionTable(size_t size_mb);

    void resize(size_t size_mb);
    void clear();
    void new_search() { current_age = (current_age + 1) & 31; }

    bool probe(U64 key, int depth, int alpha, int beta, int& score, uint16_t& best_move, int& tt_eval, bool& tt_pv, TTFlag& tt_flag, bool& tt_found, int& tt_depth, int ply, int half_moves = 0);
    void store(U64 key, int depth, int score, TTFlag flag, uint16_t best_move, int eval, bool tt_pv = false);
    void penalize(U64 key, int depth_penalty);
    uint16_t probe_move(U64 key);
    int hashfull() const;

    inline void prefetch(U64 key) const {
        if (num_clusters > 0) {
            __builtin_prefetch(&clusters[cluster_index(key)]);
        }
    }

    size_t size() const { return num_clusters * 3; }

private:
    inline size_t cluster_index(U64 key) const {
        return static_cast<size_t>((static_cast<unsigned __int128>(key) * static_cast<unsigned __int128>(num_clusters)) >> 64);
    }

    std::unique_ptr<TTCluster[]> clusters;
    size_t num_clusters = 0;
    uint8_t current_age = 0;
};

extern TranspositionTable TT;

#endif
