#include "tt.h"
#include <algorithm>
#include <atomic>
#include <cstring>

namespace {
    template <typename T>
    inline T load_relaxed(const T& v) {
        return std::atomic_ref<T>(const_cast<T&>(v)).load(std::memory_order_relaxed);
    }

    template <typename T>
    inline void store_relaxed(T& v, T val) {
        std::atomic_ref<T>(v).store(val, std::memory_order_relaxed);
    }

    inline int score_from_tt(int tt_score, int ply, int half_moves) {
        constexpr int TT_MATE_SCORE = 30000;
        constexpr int TT_TB_WIN_SCORE = 28000;
        constexpr int TT_TB_WIN_IN_MAX_PLY = TT_MATE_OR_TB_THRESHOLD - 1;

        if (tt_score >= TT_MATE_OR_TB_THRESHOLD) {
            if (tt_score > TT_TB_WIN_SCORE && TT_MATE_SCORE - tt_score > 100 - half_moves)
                return TT_TB_WIN_IN_MAX_PLY;
            if (TT_TB_WIN_SCORE - tt_score > 100 - half_moves)
                return TT_TB_WIN_IN_MAX_PLY;
            return tt_score - ply;
        }
        if (tt_score <= -TT_MATE_OR_TB_THRESHOLD) {
            if (tt_score < -TT_TB_WIN_SCORE && TT_MATE_SCORE + tt_score > 100 - half_moves)
                return -TT_TB_WIN_IN_MAX_PLY;
            if (TT_TB_WIN_SCORE + tt_score > 100 - half_moves)
                return -TT_TB_WIN_IN_MAX_PLY;
            return tt_score + ply;
        }
        return tt_score;
    }
}

TranspositionTable TT(16); // Default 16MB

TranspositionTable::TranspositionTable(size_t size_mb) {
    resize(size_mb);
}

void TranspositionTable::resize(size_t size_mb) {
    size_t target_clusters = (size_mb * 1024ULL * 1024ULL) / sizeof(TTCluster);
    if (target_clusters < 1) target_clusters = 1;

    num_clusters = target_clusters;
    clusters = std::make_unique<TTCluster[]>(num_clusters);
    clear();
}

void TranspositionTable::clear() {
    if (clusters && num_clusters > 0) {
        std::memset(clusters.get(), 0, num_clusters * sizeof(TTCluster));
    }
    current_age = 0;
}

bool TranspositionTable::probe(U64 key, int depth, int alpha, int beta, int& score, uint16_t& best_move, int& tt_eval, bool& tt_pv, TTFlag& tt_flag, bool& tt_found, int& tt_depth, int ply, int half_moves) {
    tt_eval = TT_NO_EVAL;
    tt_pv = false;
    tt_found = false;
    tt_depth = 0;
    if (num_clusters == 0) return false;

    const uint16_t k16 = static_cast<uint16_t>(key);
    const TTCluster& cluster = clusters[cluster_index(key)];
    for (int i = 0; i < 3; i++) {
        const TTEntry& e = cluster.entries[i];
        uint8_t d8 = load_relaxed(e.depth8);
        uint16_t ek16 = load_relaxed(e.key16);
        if (d8 != 0 && ek16 == k16) {
            int e_depth = static_cast<int>(d8) - 1;
            uint16_t mv16 = load_relaxed(e.move16);
            int16_t ev16 = load_relaxed(e.eval16);
            int16_t sc16 = load_relaxed(e.score16);
            uint8_t gpb = load_relaxed(e.gen_pv_bound);

            tt_found = true;
            tt_depth = e_depth;
            best_move = mv16;
            tt_eval = ev16;
            tt_pv = ((gpb >> 2) & 1) != 0;
            TTFlag flag = static_cast<TTFlag>(gpb & 3);
            tt_flag = flag;
            int tt_score = score_from_tt(sc16, ply, half_moves);
            score = tt_score;

            if (e_depth >= depth) {
                if (flag == TT_EXACT) {
                    return true;
                }
                if (flag == TT_ALPHA && tt_score <= alpha) {
                    return true;
                }
                if (flag == TT_BETA && tt_score >= beta) {
                    return true;
                }
            }
            return false;
        }
    }
    return false;
}

void TranspositionTable::store(U64 key, int depth, int score, TTFlag flag, uint16_t best_move, int eval, bool tt_pv) {
    if (num_clusters == 0) return;
    if (flag == TT_ALPHA) best_move = 0;
    const uint16_t k16 = static_cast<uint16_t>(key);
    TTCluster& cluster = clusters[cluster_index(key)];

    int16_t clamped_eval = (eval == TT_NO_EVAL) ? TT_NO_EVAL : static_cast<int16_t>(std::clamp(eval, -32767, 32767));
    int clamped_depth = std::clamp(depth, 0, 127);
    uint8_t new_depth8 = static_cast<uint8_t>(clamped_depth + 1);
    uint8_t pv_bit = tt_pv ? 4 : 0;

    int replace_idx = 0;
    int worst_val = 999999;
    bool same_key = false;

    for (int i = 0; i < 3; i++) {
        const TTEntry& e = cluster.entries[i];
        uint8_t d8 = load_relaxed(e.depth8);
        if (d8 == 0) {
            replace_idx = i;
            worst_val = -999999;
            continue;
        }
        if (load_relaxed(e.key16) == k16) {
            replace_idx = i;
            same_key = true;
            break;
        }
        int e_depth = static_cast<int>(d8) - 1;
        uint8_t gpb = load_relaxed(e.gen_pv_bound);
        int age_diff = (static_cast<int>(current_age) - static_cast<int>(gpb >> 3)) & 31;
        int val = e_depth - 4 * age_diff + ((gpb & 4) ? 4 : 0) + ((gpb & 3) == TT_EXACT ? 2 : 0);
        if (val < worst_val) {
            worst_val = val;
            replace_idx = i;
        }
    }

    TTEntry& slot = cluster.entries[replace_idx];

    if (same_key) {
        int e_depth = static_cast<int>(load_relaxed(slot.depth8)) - 1;
        uint16_t old_move16 = load_relaxed(slot.move16);
        int16_t old_eval16 = load_relaxed(slot.eval16);
        uint8_t old_gpb = load_relaxed(slot.gen_pv_bound);
        uint8_t entry_age = static_cast<uint8_t>(old_gpb >> 3);
        int pv_bonus = tt_pv ? 2 : 0;

        // Overwrite less valuable entries (Stockfish replacement policy)
        if (flag == TT_EXACT || clamped_depth + pv_bonus > e_depth - 4 || entry_age != current_age) {
            store_relaxed(slot.move16, (best_move != 0) ? best_move : old_move16);
            store_relaxed(slot.eval16, (clamped_eval != TT_NO_EVAL) ? clamped_eval : old_eval16);
            store_relaxed(slot.score16, static_cast<int16_t>(score));
            store_relaxed(slot.depth8, new_depth8);
            store_relaxed(slot.gen_pv_bound, static_cast<uint8_t>((current_age << 3) | pv_bit | (flag & 3)));
        } else {
            // Do NOT refresh age to current_age when keeping the deeper entry
            if (old_move16 == 0 && best_move != 0) {
                store_relaxed(slot.move16, best_move);
            }
            if (old_eval16 == TT_NO_EVAL && clamped_eval != TT_NO_EVAL) {
                store_relaxed(slot.eval16, clamped_eval);
            }
            // Secondary aging for non-exact decisive scores
            if (e_depth >= 5 && (old_gpb & 3) != TT_EXACT) {
                int16_t old_score16 = load_relaxed(slot.score16);
                if (std::abs(static_cast<int>(old_score16)) >= TT_MATE_OR_TB_THRESHOLD) {
                    store_relaxed(slot.depth8, static_cast<uint8_t>(std::max(1, e_depth)));
                }
            }
        }
        return;
    }

    store_relaxed(slot.move16, best_move);
    store_relaxed(slot.score16, static_cast<int16_t>(score));
    store_relaxed(slot.eval16, clamped_eval);
    store_relaxed(slot.depth8, new_depth8);
    store_relaxed(slot.gen_pv_bound, static_cast<uint8_t>((current_age << 3) | pv_bit | (flag & 3)));
    store_relaxed(slot.key16, k16);
}

void TranspositionTable::penalize(U64 key, int depth_penalty) {
    if (num_clusters == 0 || depth_penalty <= 0) return;
    const uint16_t k16 = static_cast<uint16_t>(key);
    TTCluster& cluster = clusters[cluster_index(key)];
    for (int i = 0; i < 3; i++) {
        TTEntry& e = cluster.entries[i];
        uint8_t d8 = load_relaxed(e.depth8);
        if (d8 != 0 && load_relaxed(e.key16) == k16) {
            int penalized = std::max(1, static_cast<int>(d8) - depth_penalty);
            store_relaxed(e.depth8, static_cast<uint8_t>(penalized));
            return;
        }
    }
}

uint16_t TranspositionTable::probe_move(U64 key) {
    if (num_clusters == 0) return 0;
    const uint16_t k16 = static_cast<uint16_t>(key);
    const TTCluster& cluster = clusters[cluster_index(key)];
    for (int i = 0; i < 3; i++) {
        const TTEntry& e = cluster.entries[i];
        if (load_relaxed(e.depth8) != 0 && load_relaxed(e.key16) == k16) {
            return load_relaxed(e.move16);
        }
    }
    return 0;
}

int TranspositionTable::hashfull() const {
    if (num_clusters == 0) return 0;
    size_t sample_clusters = std::min<size_t>(1000, num_clusters);
    int used = 0;
    for (size_t i = 0; i < sample_clusters; i++) {
        const TTCluster& cluster = clusters[i];
        for (int j = 0; j < 3; j++) {
            const TTEntry& e = cluster.entries[j];
            if (load_relaxed(e.depth8) != 0 && ((load_relaxed(e.gen_pv_bound) >> 3) == current_age)) {
                used++;
            }
        }
    }
    return (used * 1000) / static_cast<int>(sample_clusters * 3);
}
