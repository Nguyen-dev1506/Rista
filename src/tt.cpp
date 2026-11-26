#include "tt.h"
#include <algorithm>

namespace {
    // Packs the four "data" fields of a TTEntry into one 8-byte word, used
    // both to XOR-encode entry.key at store time and to re-derive the real
    // key at read time (see the TTEntry comment in tt.h). Pure bit-packing,
    // independent of struct layout/padding/endianness.
    inline U64 pack_data(int16_t score, int16_t eval, uint16_t best_move, int8_t depth, uint8_t flag_age) {
        return (U64)(uint16_t)score
             | ((U64)(uint16_t)eval << 16)
             | ((U64)best_move << 32)
             | ((U64)(uint8_t)depth << 48)
             | ((U64)flag_age << 56);
    }

    inline U64 real_key(const TTEntry& e) {
        return e.key ^ pack_data(e.score, e.eval, e.best_move, e.depth, e.flag_age);
    }
}

TranspositionTable TT(16); // Default 16MB

TranspositionTable::TranspositionTable(size_t size_mb) {
    resize(size_mb);
}

void TranspositionTable::resize(size_t size_mb) {
    size_t target_entries = (size_mb * 1024 * 1024) / sizeof(TTEntry);
    size_t num_entries = 1;
    while (num_entries <= target_entries) num_entries *= 2;
    num_entries /= 2;
    if (num_entries < 1) num_entries = 1;
    
    mask = num_entries - 1;
    table.resize(num_entries);
    clear();
}

void TranspositionTable::clear() {
    for (auto& entry : table) {
        entry.depth = 0;
        entry.score = 0;
        entry.eval = TT_NO_EVAL;
        entry.flag_age = TT_EXACT;
        entry.best_move = 0;
        // Keep the "real key" of an empty slot at 0, consistent with the
        // XOR encoding, so a fresh slot correctly reads back as a miss for
        // any real (essentially never exactly 0) probing key.
        entry.key = pack_data(entry.score, entry.eval, entry.best_move, entry.depth, entry.flag_age);
    }
    current_age = 0;
}

bool TranspositionTable::probe(U64 key, int depth, int alpha, int beta, int& score, uint16_t& best_move, int& tt_eval, int ply) {
    tt_eval = TT_NO_EVAL;
    if (table.empty()) return false;
    // Snapshot the whole entry once into a local copy and do every check/
    // extraction against that copy, rather than re-reading the shared slot
    // field-by-field -- narrows (does not eliminate; there's no locking)
    // the window in which a concurrent store() from another thread could
    // interleave with our own reads.
    TTEntry entry = table[key & mask];

    if (real_key(entry) == key) {
        best_move = entry.best_move;
        tt_eval = entry.eval;
        if (entry.depth >= depth) {
            TTFlag flag = static_cast<TTFlag>(entry.flag_age & 3);
            int tt_score = entry.score;
            if (tt_score >= 29900) tt_score -= ply;
            else if (tt_score <= -29900) tt_score += ply;

            if (flag == TT_EXACT) {
                score = tt_score;
                return true;
            }
            if (flag == TT_ALPHA && tt_score <= alpha) {
                score = tt_score;
                return true;
            }
            if (flag == TT_BETA && tt_score >= beta) {
                score = tt_score;
                return true;
            }
        }
    }
    return false;
}

bool TranspositionTable::probe_for_singular(U64 key, int& tt_depth, int& tt_score, TTFlag& tt_flag, int ply) {
    if (table.empty()) return false;
    TTEntry entry = table[key & mask];
    if (real_key(entry) == key) {
        tt_depth = entry.depth;
        tt_flag = static_cast<TTFlag>(entry.flag_age & 3);
        int score = entry.score;
        if (score >= 29900) score -= ply;
        else if (score <= -29900) score += ply;
        tt_score = score;
        return true;
    }
    return false;
}

void TranspositionTable::store(U64 key, int depth, int score, TTFlag flag, uint16_t best_move, int eval) {
    if (table.empty()) return;
    TTEntry& slot = table[key & mask];
    TTEntry entry = slot; // local snapshot to decide the replacement policy from

    bool same_key = (real_key(entry) == key);
    uint8_t entry_age = entry.flag_age >> 2;
    int16_t clamped_eval = (eval == TT_NO_EVAL) ? TT_NO_EVAL : static_cast<int16_t>(std::clamp(eval, -32767, 32767));

    // Replacement scheme
    if (same_key) {
        if (entry.depth > depth) {
            // Keep the deeper entry, but maybe update age/best_move/eval snapshot
            if (best_move != 0) entry.best_move = best_move;
            entry.flag_age = (current_age << 2) | (entry.flag_age & 3);
            if (clamped_eval != TT_NO_EVAL) entry.eval = clamped_eval;
            entry.key = key ^ pack_data(entry.score, entry.eval, entry.best_move, entry.depth, entry.flag_age);
            slot = entry;
            return;
        }
        if (entry.depth == depth && (entry.flag_age & 3) == TT_EXACT && flag != TT_EXACT) {
            if (best_move != 0 && entry.best_move == 0) {
                entry.best_move = best_move;
                entry.key = key ^ pack_data(entry.score, entry.eval, entry.best_move, entry.depth, entry.flag_age);
                slot = entry;
            }
            return;
        }
    } else {
        if (entry_age == current_age && entry.depth > depth) {
            return;
        }
    }

    int clamped_depth = depth;
    if (clamped_depth < 0) clamped_depth = 0;
    else if (clamped_depth > 127) clamped_depth = 127;

    entry.score = score;
    entry.eval = (clamped_eval != TT_NO_EVAL || !same_key) ? clamped_eval : entry.eval;
    entry.depth = clamped_depth;
    entry.flag_age = (current_age << 2) | (flag & 3);
    if (best_move != 0 || !same_key) {
        entry.best_move = best_move;
    }
    entry.key = key ^ pack_data(entry.score, entry.eval, entry.best_move, entry.depth, entry.flag_age);
    slot = entry;
}

uint16_t TranspositionTable::probe_move(U64 key) {
    if (table.empty()) return 0;
    TTEntry entry = table[key & mask];
    if (real_key(entry) == key) {
        return entry.best_move;
    }
    return 0;
}
