#include "tt.h"
#include <algorithm>

namespace {
    inline U64 pack_data(int16_t score, int16_t eval, uint16_t best_move, int8_t depth, uint8_t flag_age) {
        return (U64)(uint16_t)score
             | ((U64)(uint16_t)eval << 16)
             | ((U64)best_move << 32)
             | ((U64)(uint8_t)depth << 48)
             | ((U64)flag_age << 56);
    }

    inline void unpack_data(U64 d, int16_t& score, int16_t& eval, uint16_t& best_move, int8_t& depth, uint8_t& flag_age) {
        score = static_cast<int16_t>(d & 0xFFFF);
        eval = static_cast<int16_t>((d >> 16) & 0xFFFF);
        best_move = static_cast<uint16_t>((d >> 32) & 0xFFFF);
        depth = static_cast<int8_t>((d >> 48) & 0xFF);
        flag_age = static_cast<uint8_t>((d >> 56) & 0xFF);
    }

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
    U64 empty_data = pack_data(0, TT_NO_EVAL, 0, 0, TT_EXACT);
    for (size_t i = 0; i < num_clusters; i++) {
        for (int j = 0; j < 4; j++) {
            clusters[i].entries[j].data.store(empty_data, std::memory_order_relaxed);
            clusters[i].entries[j].key_xor_data.store(empty_data, std::memory_order_relaxed); // real_key == 0
        }
    }
    current_age = 0;
}

bool TranspositionTable::probe(U64 key, int depth, int alpha, int beta, int& score, uint16_t& best_move, int& tt_eval, bool& tt_pv, TTFlag& tt_flag, bool& tt_found, int ply) {
    tt_eval = TT_NO_EVAL;
    tt_pv = false;
    tt_found = false;
    if (num_clusters == 0) return false;

    const TTCluster& cluster = clusters[cluster_index(key)];
    for (int i = 0; i < 4; i++) {
        U64 d = cluster.entries[i].data.load(std::memory_order_acquire);
        U64 kx = cluster.entries[i].key_xor_data.load(std::memory_order_acquire);
        if ((kx ^ d) == key) {
            int16_t e_score, e_eval;
            uint16_t e_move;
            int8_t e_depth;
            uint8_t e_flag_age;
            unpack_data(d, e_score, e_eval, e_move, e_depth, e_flag_age);

            tt_found = true;
            best_move = e_move;
            tt_eval = e_eval;
            tt_pv = ((e_flag_age >> 2) & 1) != 0;
            TTFlag flag = static_cast<TTFlag>(e_flag_age & 3);
            tt_flag = flag;
            int tt_score = score_from_tt(e_score, ply);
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

bool TranspositionTable::probe_for_singular(U64 key, int& tt_depth, int& tt_score, TTFlag& tt_flag, int ply) {
    if (num_clusters == 0) return false;
    const TTCluster& cluster = clusters[cluster_index(key)];
    for (int i = 0; i < 4; i++) {
        U64 d = cluster.entries[i].data.load(std::memory_order_acquire);
        U64 kx = cluster.entries[i].key_xor_data.load(std::memory_order_acquire);
        if ((kx ^ d) == key) {
            int16_t e_score, e_eval;
            uint16_t e_move;
            int8_t e_depth;
            uint8_t e_flag_age;
            unpack_data(d, e_score, e_eval, e_move, e_depth, e_flag_age);

            tt_depth = e_depth;
            tt_flag = static_cast<TTFlag>(e_flag_age & 3);
            tt_score = score_from_tt(e_score, ply);
            return true;
        }
    }
    return false;
}

void TranspositionTable::store(U64 key, int depth, int score, TTFlag flag, uint16_t best_move, int eval, bool tt_pv) {
    if (num_clusters == 0) return;
    TTCluster& cluster = clusters[cluster_index(key)];

    int16_t clamped_eval = (eval == TT_NO_EVAL) ? TT_NO_EVAL : static_cast<int16_t>(std::clamp(eval, -32767, 32767));
    int clamped_depth = std::clamp(depth, 0, 127);
    uint8_t pv_bit = tt_pv ? 4 : 0;

    int replace_idx = 0;
    int worst_val = 999999;
    bool same_key = false;
    U64 matched_data = 0;

    for (int i = 0; i < 4; i++) {
        U64 d = cluster.entries[i].data.load(std::memory_order_acquire);
        U64 kx = cluster.entries[i].key_xor_data.load(std::memory_order_acquire);
        U64 rk = kx ^ d;
        if (rk == key) {
            replace_idx = i;
            same_key = true;
            matched_data = d;
            break;
        }
        if (rk == 0) {
            replace_idx = i;
            worst_val = -999999;
            continue;
        }
        int16_t e_score, e_eval;
        uint16_t e_move;
        int8_t e_depth;
        uint8_t e_flag_age;
        unpack_data(d, e_score, e_eval, e_move, e_depth, e_flag_age);
        int age_diff = (static_cast<int>(current_age) - static_cast<int>(e_flag_age >> 3)) & 31;
        int val = static_cast<int>(e_depth) - 8 * age_diff + ((e_flag_age & 3) == TT_EXACT ? 2 : 0);
        if (val < worst_val) {
            worst_val = val;
            replace_idx = i;
        }
    }

    TTEntry& slot = cluster.entries[replace_idx];

    if (same_key) {
        int16_t e_score, e_eval;
        uint16_t e_move;
        int8_t e_depth;
        uint8_t e_flag_age;
        unpack_data(matched_data, e_score, e_eval, e_move, e_depth, e_flag_age);

        if (e_depth > clamped_depth) {
            if (clamped_depth == 0) {
                return;
            }
            uint16_t new_move = (e_move != 0) ? e_move : best_move;
            uint8_t new_flag_age = (current_age << 3) | (e_flag_age & 4) | pv_bit | (e_flag_age & 3);
            int16_t new_eval = (clamped_eval != TT_NO_EVAL) ? clamped_eval : e_eval;
            U64 new_data = pack_data(e_score, new_eval, new_move, e_depth, new_flag_age);
            if (new_data != matched_data) {
                slot.data.store(new_data, std::memory_order_release);
                slot.key_xor_data.store(key ^ new_data, std::memory_order_release);
            }
            return;
        }
        if (e_depth == clamped_depth && (e_flag_age & 3) == TT_EXACT && flag != TT_EXACT) {
            uint16_t new_move = (best_move != 0 && e_move == 0) ? best_move : e_move;
            uint8_t new_flag_age = (current_age << 3) | (e_flag_age & 4) | pv_bit | TT_EXACT;
            U64 new_data = pack_data(e_score, e_eval, new_move, e_depth, new_flag_age);
            if (new_data != matched_data) {
                slot.data.store(new_data, std::memory_order_release);
                slot.key_xor_data.store(key ^ new_data, std::memory_order_release);
            }
            return;
        }

        uint16_t new_move = (best_move != 0) ? best_move : e_move;
        int16_t new_eval = (clamped_eval != TT_NO_EVAL) ? clamped_eval : e_eval;
        uint8_t new_flag_age = (current_age << 3) | pv_bit | (flag & 3);
        U64 new_data = pack_data(static_cast<int16_t>(score), new_eval, new_move, static_cast<int8_t>(clamped_depth), new_flag_age);
        if (new_data != matched_data) {
            slot.data.store(new_data, std::memory_order_release);
            slot.key_xor_data.store(key ^ new_data, std::memory_order_release);
        }
        return;
    }

    uint8_t new_flag_age = (current_age << 3) | pv_bit | (flag & 3);
    U64 new_data = pack_data(static_cast<int16_t>(score), clamped_eval, best_move, static_cast<int8_t>(clamped_depth), new_flag_age);
    slot.data.store(new_data, std::memory_order_release);
    slot.key_xor_data.store(key ^ new_data, std::memory_order_release);
}

uint16_t TranspositionTable::probe_move(U64 key) {
    if (num_clusters == 0) return 0;
    const TTCluster& cluster = clusters[cluster_index(key)];
    for (int i = 0; i < 4; i++) {
        U64 d = cluster.entries[i].data.load(std::memory_order_acquire);
        U64 kx = cluster.entries[i].key_xor_data.load(std::memory_order_acquire);
        if ((kx ^ d) == key) {
            int16_t e_score, e_eval;
            uint16_t e_move;
            int8_t e_depth;
            uint8_t e_flag_age;
            unpack_data(d, e_score, e_eval, e_move, e_depth, e_flag_age);
            return e_move;
        }
    }
    return 0;
}
