#ifndef TT_H
#define TT_H

#include "types.h"
#include <atomic>
#include <cstddef>
#include <memory>

enum TTFlag {
    TT_EXACT,
    TT_ALPHA,
    TT_BETA
};

struct TTEntry {
    // Tear-free 64-bit atomic words. key_xor_data stores (key ^ data) so that
    // concurrent reads/writes across threads can detect any torn pair via
    // (key_xor_data ^ data) == key.
    std::atomic<U64> key_xor_data;
    std::atomic<U64> data;
};

struct alignas(64) TTCluster {
    TTEntry entries[4];
}; // 64 bytes = 1 cache line, 4-way set-associative bucket

constexpr int16_t TT_NO_EVAL = -32768; // sentinel: no cached static eval for this entry
constexpr int TT_MATE_OR_TB_THRESHOLD = 27800; // normalizes both TB_WIN (28000) and MATE (30000)

class TranspositionTable {
public:
    TranspositionTable(size_t size_mb);

    void resize(size_t size_mb);
    void clear();
    void new_search() { current_age = (current_age + 1) & 31; }

    bool probe(U64 key, int depth, int alpha, int beta, int& score, uint16_t& best_move, int& tt_eval, bool& tt_pv, TTFlag& tt_flag, bool& tt_found, int ply);
    bool probe_for_singular(U64 key, int& tt_depth, int& tt_score, TTFlag& tt_flag, int ply);
    void store(U64 key, int depth, int score, TTFlag flag, uint16_t best_move, int eval, bool tt_pv = false);
    uint16_t probe_move(U64 key);

    inline void prefetch(U64 key) const {
        if (num_clusters > 0) {
            __builtin_prefetch(&clusters[cluster_index(key)]);
        }
    }

    size_t size() const { return num_clusters * 4; }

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
