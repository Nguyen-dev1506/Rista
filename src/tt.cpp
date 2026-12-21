#include "tt.h"
#include <algorithm>
#include <cstring>

namespace {
    inline int score_from_tt(int tt_score, int ply) {
        if (tt_score >= TT_MATE_OR_TB_THRESHOLD) return tt_score - ply;
        if (tt_score <= -TT_MATE_OR_TB_THRESHOLD) return tt_score + ply;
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

bool TranspositionTable::probe(U64 key, int depth, int alpha, int beta, int& score, uint16_t& best_move, int& tt_eval, bool& tt_pv, TTFlag& tt_flag, bool& tt_found, int& tt_depth, int ply) {
    tt_eval = TT_NO_EVAL;
    tt_pv = false;
    tt_found = false;
    tt_depth = 0;
    if (num_clusters == 0) return false;

    const uint16_t k16 = static_cast<uint16_t>(key);
    const TTCluster& cluster = clusters[cluster_index(key)];
    for (int i = 0; i < 3; i++) {
        TTEntry e = cluster.entries[i];
        if (e.depth8 != 0 && e.key16 == k16) {
            int e_depth = static_cast<int>(e.depth8) - 1;
            tt_found = true;
            tt_depth = e_depth;
            best_move = e.move16;
            tt_eval = e.eval16;
            tt_pv = ((e.gen_pv_bound >> 2) & 1) != 0;
            TTFlag flag = static_cast<TTFlag>(e.gen_pv_bound & 3);
            tt_flag = flag;
            int tt_score = score_from_tt(e.score16, ply);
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
        if (e.depth8 == 0) {
            replace_idx = i;
            worst_val = -999999;
            continue;
        }
        if (e.key16 == k16) {
            replace_idx = i;
            same_key = true;
            break;
        }
        int e_depth = static_cast<int>(e.depth8) - 1;
        int age_diff = (static_cast<int>(current_age) - static_cast<int>(e.gen_pv_bound >> 3)) & 31;
        int val = e_depth - 4 * age_diff + ((e.gen_pv_bound & 4) ? 4 : 0) + ((e.gen_pv_bound & 3) == TT_EXACT ? 2 : 0);
        if (val < worst_val) {
            worst_val = val;
            replace_idx = i;
        }
    }

    TTEntry& slot = cluster.entries[replace_idx];

    if (same_key) {
        TTEntry old_e = slot;
        int e_depth = static_cast<int>(old_e.depth8) - 1;

        if (e_depth > clamped_depth) {
            if (clamped_depth == 0) {
                return;
            }
            slot.move16 = (old_e.move16 != 0) ? old_e.move16 : best_move;
            slot.eval16 = (clamped_eval != TT_NO_EVAL) ? clamped_eval : old_e.eval16;
            slot.gen_pv_bound = static_cast<uint8_t>((current_age << 3) | (old_e.gen_pv_bound & 4) | pv_bit | (old_e.gen_pv_bound & 3));
            return;
        }
        if (e_depth == clamped_depth && (old_e.gen_pv_bound & 3) == TT_EXACT && flag != TT_EXACT) {
            slot.move16 = (best_move != 0 && old_e.move16 == 0) ? best_move : old_e.move16;
            slot.gen_pv_bound = static_cast<uint8_t>((current_age << 3) | (old_e.gen_pv_bound & 4) | pv_bit | TT_EXACT);
            return;
        }

        slot.move16 = (best_move != 0) ? best_move : old_e.move16;
        slot.eval16 = (clamped_eval != TT_NO_EVAL) ? clamped_eval : old_e.eval16;
        slot.score16 = static_cast<int16_t>(score);
        slot.depth8 = new_depth8;
        slot.gen_pv_bound = static_cast<uint8_t>((current_age << 3) | pv_bit | (flag & 3));
        return;
    }

    slot.key16 = k16;
    slot.move16 = best_move;
    slot.score16 = static_cast<int16_t>(score);
    slot.eval16 = clamped_eval;
    slot.depth8 = new_depth8;
    slot.gen_pv_bound = static_cast<uint8_t>((current_age << 3) | pv_bit | (flag & 3));
}

uint16_t TranspositionTable::probe_move(U64 key) {
    if (num_clusters == 0) return 0;
    const uint16_t k16 = static_cast<uint16_t>(key);
    const TTCluster& cluster = clusters[cluster_index(key)];
    for (int i = 0; i < 3; i++) {
        TTEntry e = cluster.entries[i];
        if (e.depth8 != 0 && e.key16 == k16) {
            return e.move16;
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
            if (e.depth8 != 0 && ((e.gen_pv_bound >> 3) == current_age)) {
                used++;
            }
        }
    }
    return (used * 1000) / static_cast<int>(sample_clusters * 3);
}
