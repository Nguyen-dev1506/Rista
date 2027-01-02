#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>
#include "search.h"
#include "eval.h"
#include "movegen.h"
#include "eval.h"
#include "tt.h"
#include "book.h"
#include "magic.h"
#include <iostream>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>

extern "C" {
#include "fathom/tbprobe.h"
}

namespace Search {
    alignas(64) std::atomic<bool> time_over(false);
    alignas(64) std::atomic<bool> abort_allowed(false);
    alignas(64) std::atomic<bool> is_pondering(false);
    std::atomic<bool> own_book(true);
    static bool silent_info = false;
    // A/B test switches (default true = current behavior unchanged).
    std::atomic<bool> non_pv_check_ext(true);
    std::atomic<bool> improving_bonus_on(true);
    std::atomic<bool> singular_ext_on(true);
    std::chrono::time_point<std::chrono::steady_clock> start_time;
    std::atomic<long long> start_time_ns(0);
    int max_time_ms = 0;
    long long max_nodes = 0;   // 0 = khong gioi han (xem search.h) // hard limit: absolute cutoff, checked mid-search by check_time()
    // Soft limit: target used only to decide whether to start another ID
    // iteration (checked at the top of the depth loop). Starts at the
    // baseline passed into start_search, and may be widened (never beyond
    // max_time_ms) by the main thread when the best move keeps changing.
    std::atomic<int> effective_soft_ms(0);

    // FIX (SMP crash): Fathom nap file tablebase kieu lazy va duong nap do
    // KHONG an toan da luong (xem ghi chu o src/fathom/tbcore.h). Da lam
    // `ready` volatile, nhung ta khong the kiem toan het moi trang thai chia
    // se ben trong Fathom, nen serialize luon moi lan do WDL khi Threads>1.
    // Threads==1 khong lay lock -> khong ton gi (do bench giu nguyen).
    std::mutex tb_mutex;
    bool tb_needs_lock = false;

    struct alignas(64) ThreadData {
        int thread_id = 0;
        int sel_depth = 0;
        uint64_t local_nodes = 0;
        std::atomic<uint64_t> reported_nodes{0};
        int completed_depth = 0;
        int best_score = 0;
        uint16_t best_move = 0;
        Board thread_board;
        std::thread os_thread;
        Move move_stack[130]{};
        Piece piece_stack[130]{};
        int eval_stack[130]{};
        int16_t history[2][64][64]{};
        uint16_t killer_moves[128][2]{};
        uint16_t countermove[12][64]{};
        int16_t cont_history[12][64][12][64]{};
        int16_t capture_history[12][64][6]{};
        int16_t pawn_corr_hist[2][16384]{};
        int16_t non_pawn_corr_hist[2][2][16384]{};
        int16_t minor_corr_hist[2][16384]{};
        int16_t cont_corr_hist[12][64]{};
        std::unique_ptr<Eval::PawnEntry[]> pawn_table;
        Move pv[128][128]{};
        int pv_len[128]{};
        Move best_pv[128]{};
        int best_pv_len = 0;
        int last_best_score = 0;
        uint16_t last_best_move = 0;
        Move last_best_pv[128]{};
        int last_best_pv_len = 0;
        uint16_t root_moves[256]{};
        uint64_t root_move_nodes[256]{};
        int num_root_moves = 0;

        Eval::PawnEntry* get_pawn_table() {
            if (!NNUE::is_enabled() && !pawn_table) {
                pawn_table = std::make_unique<Eval::PawnEntry[]>(Eval::PAWN_TABLE_SIZE);
            }
            return pawn_table.get();
        }

        void clear_tables() {
            std::memset(history, 0, sizeof(history));
            std::memset(killer_moves, 0, sizeof(killer_moves));
            std::memset(countermove, 0, sizeof(countermove));
            std::memset(cont_history, 0, sizeof(cont_history));
            std::memset(capture_history, 0, sizeof(capture_history));
            std::memset(pawn_corr_hist, 0, sizeof(pawn_corr_hist));
            std::memset(non_pawn_corr_hist, 0, sizeof(non_pawn_corr_hist));
            std::memset(minor_corr_hist, 0, sizeof(minor_corr_hist));
            std::memset(cont_corr_hist, 0, sizeof(cont_corr_hist));
            if (pawn_table) {
                std::fill_n(pawn_table.get(), Eval::PAWN_TABLE_SIZE, Eval::PawnEntry{});
            }
        }
    };

    std::vector<std::unique_ptr<ThreadData>> thread_pool;
    std::mutex pool_mutex;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    bool shutting_down = false;
    uint64_t search_gen = 0;
    int active_workers = 0;
    int target_threads = 0;
    const Board* root_board_ptr = nullptr;
    int root_depth_limit = 0;
    int root_soft_time_ms = 0;
    ThreadData* active_tds[128]{};
    int active_num_threads = 1;

    inline uint64_t get_total_nodes() {
        uint64_t total = 0;
        for (int i = 0; i < active_num_threads; i++) {
            if (active_tds[i]) {
                total += active_tds[i]->reported_nodes.load(std::memory_order_relaxed);
            }
        }
        return total;
    }

    void run_worker(int thread_id, const Board& board, int depth_limit, int soft_time_ms);

    void worker_loop(int thread_id) {
        uint64_t my_gen = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(pool_mutex);
            cv_start.wait(lk, [&]() {
                return shutting_down || (search_gen != my_gen && thread_id < target_threads);
            });
            if (shutting_down) break;
            my_gen = search_gen;
            const Board* b = root_board_ptr;
            int dl = root_depth_limit;
            int st = root_soft_time_ms;
            lk.unlock();

            run_worker(thread_id, *b, dl, st);

            lk.lock();
            if (--active_workers == 0) {
                cv_done.notify_one();
            }
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(pool_mutex);
            if (shutting_down) return;
            shutting_down = true;
            time_over.store(true, std::memory_order_relaxed);
            abort_allowed.store(true, std::memory_order_relaxed);
        }
        cv_start.notify_all();
        for (auto& td : thread_pool) {
            if (td && td->os_thread.joinable()) {
                td->os_thread.join();
            }
        }
    }

    struct PoolGuard {
        ~PoolGuard() { shutdown(); }
    } pool_guard;

    ThreadData& get_thread_data(int id) {
        std::lock_guard<std::mutex> lk(pool_mutex);
        while ((int)thread_pool.size() <= id) {
            auto td = std::make_unique<ThreadData>();
            td->thread_id = (int)thread_pool.size();
            thread_pool.push_back(std::move(td));
        }
        return *thread_pool[id];
    }

    int LMR[64][64];
    bool lmr_initialized = false;
    void init_LMR() {
        if (lmr_initialized) return;
        for (int d = 0; d < 64; d++) {
            for (int m = 0; m < 64; m++) {
                if (d >= 1 && m >= 1) {
                    LMR[d][m] = static_cast<int>(1024.0 * (0.75 + std::log(d) * std::log(m) / 2.15));
                } else {
                    LMR[d][m] = 0;
                }
            }
        }
        lmr_initialized = true;
    }

    const int INF = 31000;
    const int MATE = 30000;
    const int TB_WIN_SCORE = 28000;
    inline bool is_mate_score(int s) { return s > TB_WIN_SCORE - 200 || s < -TB_WIN_SCORE + 200; }

    void clear_history() {
        std::lock_guard<std::mutex> lk(pool_mutex);
        for (auto& td : thread_pool) {
            if (td) td->clear_tables();
        }
    }

    inline int score_to_tt(int score, int ply) {
        if (score >= TT_MATE_OR_TB_THRESHOLD) return score + ply;
        if (score <= -TT_MATE_OR_TB_THRESHOLD) return score - ply;
        return score;
    }

    inline bool should_abort(const ThreadData& td) {
        return time_over.load(std::memory_order_relaxed) &&
               (td.thread_id > 0 || abort_allowed.load(std::memory_order_relaxed));
    }

    void ponderhit() {
        start_time_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
        is_pondering.store(false, std::memory_order_release);
    }

    void check_time(int thread_id) {
        if (is_pondering.load(std::memory_order_acquire)) return;
        if (max_nodes > 0 && static_cast<long long>(get_total_nodes()) >= max_nodes) {
            time_over.store(true, std::memory_order_relaxed);
            return;
        }
        if (thread_id == 0 && max_time_ms > 0) {
            long long now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
            long long elapsed_ms = (now_ns - start_time_ns.load(std::memory_order_relaxed)) / 1000000LL;
            if (elapsed_ms >= max_time_ms) {
                time_over.store(true, std::memory_order_relaxed);
            }
        }
    }

    bool is_draw(const Board& board, int ply) {
        if (board.half_moves >= 100) return true;
        int root_state_ply = board.state_ply - ply;
        int end = std::max(0, board.state_ply - board.half_moves);
        int count = 0;
        for (int i = board.state_ply - 2; i >= end; i -= 2) {
            if (board.state_history[i].hash == board.hash_key) {
                // If repeated within the current search path, it's an infinite cycle -> immediate draw
                if (i >= root_state_ply) return true;
                // If repeated from actual game history, need 2 prior occurrences to make it 3-fold
                count++;
                if (count >= 2) return true;
            }
        }
        return false;
    }

    bool see_ge(const Board& board, Move move, int threshold) {
        Square from = move.from();
        Square to = move.to();
        Piece p = board.piece_on(from);
        if (p == EMPTY_PIECE) return 0 >= threshold;

        Piece target = board.piece_on(to);
        int swap = (target != EMPTY_PIECE ? Eval::PieceValueMG[piece_type(target)] : 0) - threshold;
        Piece attacker = p;

        if (move.flags() >= N_PROMO) {
            Piece promo_piece = static_cast<Piece>((board.side_to_move == WHITE ? W_KNIGHT : B_KNIGHT) + (move.flags() & 3));
            swap += Eval::PieceValueMG[piece_type(promo_piece)] - Eval::PieceValueMG[PAWN];
            attacker = promo_piece;
        } else if (move.flags() == EP_CAPTURE) {
            swap += Eval::PieceValueMG[PAWN];
        }

        if (swap < 0) return false;

        swap = Eval::PieceValueMG[piece_type(attacker)] - swap;
        if (swap <= 0) return true;

        U64 occ = board.occ() ^ (1ULL << from);
        if (move.flags() == EP_CAPTURE) {
            Square cap_sq = (board.side_to_move == WHITE) ? static_cast<Square>(to - 8) : static_cast<Square>(to + 8);
            occ ^= (1ULL << cap_sq);
        }

        Color stm = (board.side_to_move == WHITE) ? BLACK : WHITE;
        int res = 1;

        while (true) {
            Square atk_sq = NO_SQ;
            Piece atk_piece = EMPTY_PIECE;

            U64 side_occ = board.colors[stm] & occ;
            if (side_occ) {
                U64 p_att = Bitboards::PawnAttacks[stm == WHITE ? BLACK : WHITE][to] & board.pieces[stm == WHITE ? W_PAWN : B_PAWN] & occ;
                if (p_att) { atk_sq = static_cast<Square>(std::countr_zero(p_att)); atk_piece = stm == WHITE ? W_PAWN : B_PAWN; }
                else {
                    U64 n_att = Bitboards::KnightAttacks[to] & board.pieces[stm == WHITE ? W_KNIGHT : B_KNIGHT] & occ;
                    if (n_att) { atk_sq = static_cast<Square>(std::countr_zero(n_att)); atk_piece = stm == WHITE ? W_KNIGHT : B_KNIGHT; }
                    else {
                        U64 b_rays = Magic::get_bishop_attacks(to, occ);
                        U64 b_att = b_rays & board.pieces[stm == WHITE ? W_BISHOP : B_BISHOP] & occ;
                        if (b_att) { atk_sq = static_cast<Square>(std::countr_zero(b_att)); atk_piece = stm == WHITE ? W_BISHOP : B_BISHOP; }
                        else {
                            U64 r_rays = Magic::get_rook_attacks(to, occ);
                            U64 r_att = r_rays & board.pieces[stm == WHITE ? W_ROOK : B_ROOK] & occ;
                            if (r_att) { atk_sq = static_cast<Square>(std::countr_zero(r_att)); atk_piece = stm == WHITE ? W_ROOK : B_ROOK; }
                            else {
                                U64 q_att = (b_rays | r_rays) & board.pieces[stm == WHITE ? W_QUEEN : B_QUEEN] & occ;
                                if (q_att) { atk_sq = static_cast<Square>(std::countr_zero(q_att)); atk_piece = stm == WHITE ? W_QUEEN : B_QUEEN; }
                                else {
                                    U64 k_att = Bitboards::KingAttacks[to] & board.pieces[stm == WHITE ? W_KING : B_KING] & occ;
                                    if (k_att) { atk_sq = static_cast<Square>(std::countr_zero(k_att)); atk_piece = stm == WHITE ? W_KING : B_KING; }
                                }
                            }
                        }
                    }
                }
            }

            if (atk_sq == NO_SQ) break;

            res ^= 1;
            swap = Eval::PieceValueMG[piece_type(atk_piece)] - swap;
            if (swap < res) break;

            occ ^= (1ULL << atk_sq);
            stm = (stm == WHITE) ? BLACK : WHITE;
        }

        return res != 0;
    }

    inline int get_quiet_history(const ThreadData& td, const Board& board, Move m, int ply) {
        int hist = td.history[board.side_to_move][m.from()][m.to()];
        Piece curr_piece = board.piece_on(m.from());
        if (ply > 0 && td.move_stack[ply].move != 0 && td.piece_stack[ply] != EMPTY_PIECE) {
            hist += td.cont_history[td.piece_stack[ply]][td.move_stack[ply].to()][curr_piece][m.to()];
        }
        if (ply > 1 && td.move_stack[ply - 1].move != 0 && td.piece_stack[ply - 1] != EMPTY_PIECE) {
            hist += td.cont_history[td.piece_stack[ply - 1]][td.move_stack[ply - 1].to()][curr_piece][m.to()];
        }
        if (ply > 3 && td.move_stack[ply - 3].move != 0 && td.piece_stack[ply - 3] != EMPTY_PIECE) {
            hist += td.cont_history[td.piece_stack[ply - 3]][td.move_stack[ply - 3].to()][curr_piece][m.to()];
        }
        if (ply > 5 && td.move_stack[ply - 5].move != 0 && td.piece_stack[ply - 5] != EMPTY_PIECE) {
            hist += td.cont_history[td.piece_stack[ply - 5]][td.move_stack[ply - 5].to()][curr_piece][m.to()] / 2;
        }
        return hist;
    }

    inline int get_eval_correction(const ThreadData& td, const Board& board, int ply) {
        int corr = td.pawn_corr_hist[board.side_to_move][board.pawn_key & 16383]
                 + (td.non_pawn_corr_hist[board.side_to_move][WHITE][board.non_pawn_key[WHITE] & 16383] * 3) / 4
                 + (td.non_pawn_corr_hist[board.side_to_move][BLACK][board.non_pawn_key[BLACK] & 16383] * 3) / 4
                 + td.minor_corr_hist[board.side_to_move][board.minor_key & 16383];
        if (ply > 0 && td.move_stack[ply].move != 0 && td.piece_stack[ply] != EMPTY_PIECE) {
            corr += td.cont_corr_hist[td.piece_stack[ply]][td.move_stack[ply].to()] / 2;
        }
        return corr / 192;
    }

    inline bool is_tactical_for_picker(Move m) {
        uint16_t f = m.flags();
        return f == CAPTURE || f == EP_CAPTURE || f == Q_PROMO || f >= N_PROMO_CAP;
    }

    void score_qs_moves(const ThreadData& td, const Board& board, const MoveList& list, uint16_t tt_move, int* scores) {
        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            if (m.move == tt_move) {
                scores[i] = 2000000;
            } else if (m.flags() == CAPTURE || m.flags() == EP_CAPTURE || m.flags() >= N_PROMO_CAP) {
                Piece attacker = board.piece_on(m.from());
                Piece victim = board.piece_on(m.to());
                if (victim == EMPTY_PIECE) victim = W_PAWN;
                int v_val = Eval::PieceValueMG[piece_type(victim)];
                int a_val = Eval::PieceValueMG[piece_type(attacker)];
                int cap_hist = td.capture_history[attacker][m.to()][piece_type(victim)];
                scores[i] = 1000000 + v_val * 100 - a_val * 10 + cap_hist / 16;
                if (m.flags() >= N_PROMO_CAP) {
                    PieceType pt = static_cast<PieceType>(KNIGHT + (m.flags() & 3));
                    scores[i] += Eval::PieceValueMG[pt];
                }
            } else if (m.flags() >= N_PROMO) {
                PieceType pt = static_cast<PieceType>(KNIGHT + (m.flags() & 3));
                scores[i] = (m.flags() == Q_PROMO ? 950000 : 100000) + Eval::PieceValueMG[pt];
            } else {
                scores[i] = td.history[board.side_to_move][m.from()][m.to()];
            }
        }
    }

    inline Move pick_best_move(MoveList& list, int* scores, int idx) {
        int best_i = idx;
        int best_s = scores[idx];
        for (int i = idx + 1; i < list.count; i++) {
            if (scores[i] > best_s) {
                best_s = scores[i];
                best_i = i;
            }
        }
        Move m = list.moves[best_i];
        list.moves[best_i] = list.moves[idx];
        scores[best_i] = scores[idx];
        return m;
    }

    struct MovePicker {
        enum Stage {
            STAGE_TT,
            STAGE_GOOD_CAPTURES,
            STAGE_KILLER_1,
            STAGE_KILLER_2,
            STAGE_COUNTERMOVE,
            STAGE_QUIETS,
            STAGE_BAD_CAPTURES,
            STAGE_DONE
        };

        const ThreadData& td;
        const Board& board;
        uint16_t tt_move;
        uint16_t k1, k2, cm;
        int ply;
        bool in_check;
        Stage stage;
        Stage stage_yielded = STAGE_TT;

        MoveList list;
        int cap_count = 0;
        int cap_idx = 0;
        int cap_scores[256]{};

        Move bad_caps[64]{};
        int bad_cap_count = 0;
        int bad_cap_idx = 0;

        int quiet_idx = 0;
        int quiet_scores[256]{};
        bool quiets_scored = false;
        bool quiets_generated = false;
        bool moves_generated = false;
        bool skip_sort = false;

        MovePicker(const ThreadData& td_, const Board& board_, uint16_t tt_m, int ply_, bool in_chk)
            : td(td_), board(board_), tt_move(tt_m), ply(ply_), in_check(in_chk), stage(STAGE_TT) {
            k1 = td.killer_moves[ply][0];
            k2 = td.killer_moves[ply][1];
            cm = (ply > 0 && td.move_stack[ply].move != 0 && td.piece_stack[ply] != EMPTY_PIECE)
                 ? td.countermove[td.piece_stack[ply]][td.move_stack[ply].to()]
                 : 0;
        }

        void generate_and_score_captures() {
            if (in_check) {
                MoveGen::generate_evasions(board, list, true);
            } else {
                MoveGen::generate_pseudo_legal(board, list, true);
            }

            if (tt_move != 0) {
                for (int i = 0; i < list.count; i++) {
                    if (list.moves[i].move == tt_move) {
                        list.moves[i] = list.moves[--list.count];
                        break;
                    }
                }
            }

            cap_count = list.count;

            for (int i = 0; i < cap_count; i++) {
                Move m = list.moves[i];
                if (m.flags() == Q_PROMO) {
                    cap_scores[i] = 950000 + Eval::PieceValueMG[QUEEN];
                } else {
                    Piece attacker = board.piece_on(m.from());
                    Piece victim = board.piece_on(m.to());
                    if (victim == EMPTY_PIECE) victim = W_PAWN;
                    int v_val = Eval::PieceValueMG[piece_type(victim)];
                    int a_val = Eval::PieceValueMG[piece_type(attacker)];
                    int cap_hist = td.capture_history[attacker][m.to()][piece_type(victim)];
                    cap_scores[i] = 1000000 + v_val * 100 - a_val * 10 + cap_hist / 16;
                    if (m.flags() >= N_PROMO_CAP) {
                        PieceType pt = static_cast<PieceType>(KNIGHT + (m.flags() & 3));
                        cap_scores[i] += Eval::PieceValueMG[pt];
                    }
                }
            }
            quiet_idx = cap_count;
            moves_generated = true;
        }

        Move next() {
            while (stage != STAGE_DONE) {
                switch (stage) {
                    case STAGE_TT: {
                        stage = STAGE_GOOD_CAPTURES;
                        if (tt_move != 0 && board.is_pseudo_legal(tt_move)) {
                            stage_yielded = STAGE_TT;
                            return Move(tt_move);
                        }
                        break;
                    }
                    case STAGE_GOOD_CAPTURES: {
                        if (!moves_generated) {
                            generate_and_score_captures();
                        }
                        while (cap_idx < cap_count) {
                            int best_i = cap_idx;
                            int best_s = cap_scores[cap_idx];
                            for (int i = cap_idx + 1; i < cap_count; i++) {
                                if (cap_scores[i] > best_s) {
                                    best_s = cap_scores[i];
                                    best_i = i;
                                }
                            }
                            Move m = list.moves[best_i];
                            list.moves[best_i] = list.moves[cap_idx];
                            cap_scores[best_i] = cap_scores[cap_idx];
                            cap_idx++;

                            if (m.flags() != Q_PROMO) {
                                Piece attacker = board.piece_on(m.from());
                                Piece victim = board.piece_on(m.to());
                                if (victim == EMPTY_PIECE) victim = W_PAWN;
                                int cap_hist = td.capture_history[attacker][m.to()][piece_type(victim)];
                                int see_thresh = std::clamp(-cap_hist / 64, -120, 0);
                                if (!see_ge(board, m, see_thresh)) {
                                    if (bad_cap_count < 64) {
                                        bad_caps[bad_cap_count++] = m;
                                    }
                                    continue;
                                }
                            }
                            stage_yielded = STAGE_GOOD_CAPTURES;
                            return m;
                        }
                        stage = STAGE_KILLER_1;
                        break;
                    }
                    case STAGE_KILLER_1: {
                        stage = STAGE_KILLER_2;
                        if (k1 != 0 && k1 != tt_move && !is_tactical_for_picker(Move(k1)) && board.is_pseudo_legal(k1)) {
                            stage_yielded = STAGE_KILLER_1;
                            return Move(k1);
                        }
                        break;
                    }
                    case STAGE_KILLER_2: {
                        stage = STAGE_COUNTERMOVE;
                        if (k2 != 0 && k2 != tt_move && k2 != k1 && !is_tactical_for_picker(Move(k2)) && board.is_pseudo_legal(k2)) {
                            stage_yielded = STAGE_KILLER_2;
                            return Move(k2);
                        }
                        break;
                    }
                    case STAGE_COUNTERMOVE: {
                        stage = STAGE_QUIETS;
                        if (cm != 0 && cm != tt_move && cm != k1 && cm != k2 && !is_tactical_for_picker(Move(cm)) && board.is_pseudo_legal(cm)) {
                            stage_yielded = STAGE_COUNTERMOVE;
                            return Move(cm);
                        }
                        break;
                    }
                    case STAGE_QUIETS: {
                        if (!quiets_generated) {
                            quiets_generated = true;
                            if (in_check) {
                                MoveGen::generate_evasions_quiets(board, list);
                            } else {
                                MoveGen::generate_quiets(board, list);
                            }
                            for (int i = quiet_idx; i < list.count; ) {
                                uint16_t mv = list.moves[i].move;
                                if (mv == tt_move || mv == k1 || mv == k2 || mv == cm) {
                                    list.moves[i] = list.moves[--list.count];
                                } else {
                                    i++;
                                }
                            }
                        }
                        if (!skip_sort && !quiets_scored) {
                            for (int i = quiet_idx; i < list.count; i++) {
                                Move m = list.moves[i];
                                if (m.flags() >= N_PROMO) {
                                    quiet_scores[i] = (m.flags() == N_PROMO) ? -50000 : -100000;
                                } else {
                                    quiet_scores[i] = get_quiet_history(td, board, m, ply);
                                }
                            }
                            quiets_scored = true;
                        }
                        if (quiet_idx < list.count) {
                            if (skip_sort) {
                                stage_yielded = STAGE_QUIETS;
                                return list.moves[quiet_idx++];
                            }
                            int best_i = quiet_idx;
                            int best_s = quiet_scores[quiet_idx];
                            for (int i = quiet_idx + 1; i < list.count; i++) {
                                if (quiet_scores[i] > best_s) {
                                    best_s = quiet_scores[i];
                                    best_i = i;
                                }
                            }
                            Move m = list.moves[best_i];
                            list.moves[best_i] = list.moves[quiet_idx];
                            quiet_scores[best_i] = quiet_scores[quiet_idx];
                            quiet_idx++;
                            stage_yielded = STAGE_QUIETS;
                            return m;
                        }
                        stage = STAGE_BAD_CAPTURES;
                        break;
                    }
                    case STAGE_BAD_CAPTURES: {
                        if (bad_cap_idx < bad_cap_count) {
                            stage_yielded = STAGE_BAD_CAPTURES;
                            return bad_caps[bad_cap_idx++];
                        }
                        stage = STAGE_DONE;
                        break;
                    }
                    case STAGE_DONE:
                        break;
                }
            }
            return Move(0);
        }
    };

    int quiescence(ThreadData& td, Board& board, int alpha, int beta, int ply) {
        if (should_abort(td)) return 0;
        if (ply > td.sel_depth) td.sel_depth = ply;
        if (ply >= 127) return Eval::evaluate(board, td.get_pawn_table());
        
        td.local_nodes++;
        if ((td.local_nodes & 1023) == 0) {
            td.reported_nodes.store(td.local_nodes, std::memory_order_relaxed);
            check_time(td.thread_id);
        }

        bool is_pv = (beta - alpha > 1);
        int original_alpha = alpha;
        bool in_check = board.is_in_check(board.side_to_move);
        if (is_draw(board, ply)) {
            if (in_check && board.half_moves >= 100) {
                MoveList chk_list;
                MoveGen::generate_evasions(board, chk_list, false);
                bool has_legal = false;
                for (int i = 0; i < chk_list.count; i++) {
                    board.make_move(chk_list.moves[i]);
                    bool legal = !board.is_in_check((board.side_to_move == WHITE) ? BLACK : WHITE);
                    board.unmake_move(chk_list.moves[i]);
                    if (legal) { has_legal = true; break; }
                }
                if (!has_legal) return -MATE + ply;
            }
            return 0;
        }

        uint16_t tt_move = 0;
        int tt_score = 0;
        int tt_eval = TT_NO_EVAL;
        bool tt_was_pv = false;
        TTFlag tt_flag = TT_EXACT;
        bool tt_found = false;
        int tt_depth = 0;
        if (TT.probe(board.hash_key, 0, alpha, beta, tt_score, tt_move, tt_eval, tt_was_pv, tt_flag, tt_found, tt_depth, ply) && !is_pv) {
            return tt_score;
        }
        bool tt_pv = is_pv || tt_was_pv;

        int raw_eval = TT_NO_EVAL;
        int stand_pat = 0;
        int best_score = -INF;
        if (!in_check) {
            raw_eval = (tt_eval != TT_NO_EVAL) ? tt_eval : Eval::evaluate(board, td.get_pawn_table(), false);
            int scaled_eval = Eval::apply_fifty_move_scale(raw_eval, board.half_moves);
            stand_pat = std::clamp(scaled_eval + get_eval_correction(td, board, ply), -TB_WIN_SCORE + 300, TB_WIN_SCORE - 300);
            if (tt_found && !is_mate_score(tt_score)) {
                if (tt_flag == TT_EXACT ||
                    (tt_flag == TT_BETA && tt_score > stand_pat) ||
                    (tt_flag == TT_ALPHA && tt_score < stand_pat)) {
                    stand_pat = tt_score;
                }
            }
            best_score = stand_pat;
            if (stand_pat >= beta) {
                if (!tt_found) {
                    TT.store(board.hash_key, 0, score_to_tt(stand_pat, ply), TT_BETA, 0, raw_eval, tt_pv);
                }
                return stand_pat;
            }
            if (alpha < stand_pat) alpha = stand_pat;
        }

        MoveList list;
        if (in_check) {
            MoveGen::generate_evasions(board, list, false);
        } else {
            MoveGen::generate_pseudo_legal(board, list, true);
        }
        int qs_scores[256];
        score_qs_moves(td, board, list, tt_move, qs_scores);

        int legal_moves = 0;
        uint16_t best_move = 0;
        U64 qs_checkers = in_check ? board.checkers_for(board.side_to_move) : 0ULL;
        U64 qs_pinned = board.blockers_for_king(board.side_to_move);
        for (int i = 0; i < list.count; i++) {
            Move m = pick_best_move(list, qs_scores, i);
            
            bool is_capture = (m.flags() == CAPTURE || m.flags() == EP_CAPTURE || m.flags() >= N_PROMO_CAP);
            bool is_promo = (m.flags() >= N_PROMO);

            // In quiescence, ignore quiet minor underpromotions (Rook/Bishop/Knight) to prevent tree explosion
            if (!in_check && is_promo && m.flags() != Q_PROMO && m.flags() < N_PROMO_CAP) {
                continue;
            }

            if (!in_check && (is_capture || is_promo)) {
                int gain_val = 0;
                if (is_capture) {
                    Piece victim = board.piece_on(m.to());
                    gain_val += (victim != EMPTY_PIECE) ? Eval::PieceValueMG[piece_type(victim)] : Eval::PieceValueMG[PAWN];
                }
                if (is_promo) {
                    PieceType promo_pt = static_cast<PieceType>(KNIGHT + (m.flags() & 3));
                    gain_val += Eval::PieceValueMG[promo_pt] - Eval::PieceValueMG[PAWN];
                }
                
                int delta_margin = NNUE::is_enabled() ? (gain_val * 3 / 2 + 250) : (gain_val + 200);
                if (stand_pat + delta_margin <= alpha) {
                    continue;
                }
                if (is_capture && !see_ge(board, m, 0)) {
                    continue;
                }
            }

            if (!board.is_legal(m, qs_checkers, qs_pinned)) {
                continue;
            }

            Piece moved_piece = board.piece_on(m.from());
            board.make_move(m);
            TT.prefetch(board.hash_key);
            legal_moves++;
            td.move_stack[ply + 1] = m;
            td.piece_stack[ply + 1] = moved_piece;
            int score = -quiescence(td, board, -beta, -alpha, ply + 1);
            board.unmake_move(m);

            if (should_abort(td)) return 0;

            if (score > best_score) {
                best_score = score;
                best_move = m.move;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) break;
                }
            }
        }
        
        if (in_check && legal_moves == 0) {
            TT.store(board.hash_key, 0, score_to_tt(-MATE + ply, ply), TT_EXACT, 0, TT_NO_EVAL, tt_pv);
            return -MATE + ply;
        }

        TTFlag flag = TT_EXACT;
        if (best_score <= original_alpha) flag = TT_ALPHA;
        else if (best_score >= beta) flag = TT_BETA;

        TT.store(board.hash_key, 0, score_to_tt(best_score, ply), flag, (flag == TT_ALPHA) ? 0 : best_move, in_check ? TT_NO_EVAL : raw_eval, tt_pv);
        
        return best_score;
    }

    int negamax(ThreadData& td, Board& board, int depth, int ply, int alpha, int beta, bool do_null, int root_depth, bool cut_node, uint16_t excluded_move = 0) {
        td.pv_len[ply] = 0;

        if (depth <= 0) {
            return quiescence(td, board, alpha, beta, ply);
        }

        td.local_nodes++;
        if ((td.local_nodes & 1023) == 0) {
            td.reported_nodes.store(td.local_nodes, std::memory_order_relaxed);
            check_time(td.thread_id);
        }
        
        if (should_abort(td)) return 0;

        if (ply >= 127) return Eval::evaluate(board, td.get_pawn_table());

        bool in_check = board.is_in_check(board.side_to_move);

        if (ply > 0 && is_draw(board, ply)) {
            if (board.half_moves >= 100 && in_check) {
                MoveList chk_list;
                MoveGen::generate_evasions(board, chk_list, false);
                bool has_legal = false;
                for (int i = 0; i < chk_list.count; i++) {
                    board.make_move(chk_list.moves[i]);
                    bool legal = !board.is_in_check((board.side_to_move == WHITE) ? BLACK : WHITE);
                    board.unmake_move(chk_list.moves[i]);
                    if (legal) { has_legal = true; break; }
                }
                if (!has_legal) return -MATE + ply;
            }
            return 0;
        }

        bool is_pv = (beta - alpha > 1);

        if (ply > 0) {
            alpha = std::max(alpha, -MATE + ply);
            beta  = std::min(beta,   MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        int original_alpha = alpha;

        uint16_t tt_move = 0;
        int tt_score = 0;
        int tt_eval = TT_NO_EVAL;
        bool tt_was_pv = false;
        TTFlag tt_flag = TT_EXACT;
        bool tt_found = false;
        int tt_depth = 0;
        bool tt_hit = (excluded_move == 0) && TT.probe(board.hash_key, depth, alpha, beta, tt_score, tt_move, tt_eval, tt_was_pv, tt_flag, tt_found, tt_depth, ply);
        if (ply > 0 && tt_hit && !is_pv) {
            return tt_score;
        }
        bool tt_pv = is_pv || tt_was_pv;

        int piece_count = board.total_pieces;
        if (excluded_move == 0 && (unsigned)piece_count <= TB_LARGEST && board.castle_rights == 0 && board.half_moves == 0 && !is_pv && (!tb_needs_lock || depth >= 2)) {
            uint64_t _white = board.colors[WHITE];
            uint64_t _black = board.colors[BLACK];
            uint64_t _kings = board.pieces[KING] | board.pieces[KING+6];
            uint64_t _queens = board.pieces[QUEEN] | board.pieces[QUEEN+6];
            uint64_t _rooks = board.pieces[ROOK] | board.pieces[ROOK+6];
            uint64_t _bishops = board.pieces[BISHOP] | board.pieces[BISHOP+6];
            uint64_t _knights = board.pieces[KNIGHT] | board.pieces[KNIGHT+6];
            uint64_t _pawns = board.pieces[PAWN] | board.pieces[PAWN+6];
            unsigned _ep = (board.en_passant != 64) ? board.en_passant : 0;
            bool _turn = (board.side_to_move == WHITE);

            unsigned tb_res;
            if (tb_needs_lock) {
                std::lock_guard<std::mutex> tb_lk(tb_mutex);
                tb_res = tb_probe_wdl(_white, _black, _kings, _queens, _rooks, _bishops, _knights, _pawns, 0, 0, _ep, _turn);
            } else {
                tb_res = tb_probe_wdl(_white, _black, _kings, _queens, _rooks, _bishops, _knights, _pawns, 0, 0, _ep, _turn);
            }
            if (tb_res != 0xFFFFFFFF) { // TB_RESULT_FAILED
                int tb_score = 0;
                TTFlag tb_flag = TT_EXACT;
                if (tb_res == 4) { tb_score = TB_WIN_SCORE - ply; tb_flag = TT_BETA; }
                else if (tb_res == 0) { tb_score = -TB_WIN_SCORE + ply; tb_flag = TT_ALPHA; }
                else if (tb_res == 2 || tb_res == 3 || tb_res == 1) { tb_score = 0; tb_flag = TT_EXACT; }

                if (tb_res == 4 || tb_res == 0 || tb_res == 2) {
                    if ((tb_flag == TT_EXACT) ||
                        (tb_flag == TT_BETA && tb_score >= beta) ||
                        (tb_flag == TT_ALPHA && tb_score <= alpha)) {
                        TT.store(board.hash_key, depth, score_to_tt(tb_score, ply), tb_flag, 0, TT_NO_EVAL);
                        return tb_score;
                    }
                }
            }
        }

        int raw_eval = TT_NO_EVAL;
        int scaled_eval = 0;
        int eval = 0;
        bool improving = false;
        if (!in_check) {
            raw_eval = (tt_eval != TT_NO_EVAL) ? tt_eval : Eval::evaluate(board, td.get_pawn_table(), false);
            scaled_eval = Eval::apply_fifty_move_scale(raw_eval, board.half_moves);
            eval = std::clamp(scaled_eval + get_eval_correction(td, board, ply), -TB_WIN_SCORE + 300, TB_WIN_SCORE - 300);
            td.eval_stack[ply] = eval;
            if (ply >= 2 && td.eval_stack[ply - 2] != -INF) {
                improving = (eval > td.eval_stack[ply - 2]);
            } else if (ply >= 4 && td.eval_stack[ply - 4] != -INF) {
                improving = (eval > td.eval_stack[ply - 4]);
            }
            if (tt_found && !is_mate_score(tt_score)) {
                if (tt_flag == TT_EXACT ||
                    (tt_flag == TT_BETA && tt_score > eval) ||
                    (tt_flag == TT_ALPHA && tt_score < eval)) {
                    eval = tt_score;
                }
            }
        } else {
            td.eval_stack[ply] = -INF;
        }

        int non_pawn_count = board.minor_cnt[board.side_to_move] + board.major_cnt[board.side_to_move];

        if (excluded_move == 0 && !is_pv && !in_check && depth <= 6 && !is_mate_score(beta)) {
            int margin = 85 * depth;
            if (!improving && improving_bonus_on.load(std::memory_order_relaxed)) margin += 25 * depth;
            if (tt_pv) margin += 20 * depth;
            if (eval - margin >= beta) {
                return eval;
            }
        }

        // Razoring
        int razor_margin = 300 * depth;
        if (excluded_move == 0 && !in_check && !is_pv && depth <= 3 && !is_mate_score(alpha) && eval + razor_margin <= alpha) {
            int r = quiescence(td, board, alpha, beta, ply);
            if (r <= alpha) return r;
        }

        if (excluded_move == 0 && depth >= 4 && tt_move == 0 && !in_check) {
            depth--; // IIR
        }

        if (excluded_move == 0 && do_null && !is_pv && !in_check && depth >= 3 && ply > 0 && non_pawn_count > 0
            && !is_mate_score(beta) && eval >= beta) {
            board.make_null_move();
            td.move_stack[ply + 1] = Move(0);
            td.piece_stack[ply + 1] = EMPTY_PIECE;
            
            int R = 3 + depth / 4 + std::min(3, std::max(0, (eval - beta) / 200));
            int null_score = -negamax(td, board, depth - 1 - R, ply + 1, -beta, -beta + 1, false, root_depth, !cut_node);
            
            board.unmake_null_move();
            
            if (should_abort(td)) return 0;
            if (null_score >= beta) {
                if (depth >= 12 || non_pawn_count == 1) {
                    int v_score = negamax(td, board, depth - 1 - R, ply, beta - 1, beta, false, root_depth, false);
                    if (should_abort(td)) return 0;
                    if (v_score >= beta) return beta;
                } else {
                    return beta;
                }
            }
        }

        // ProbCut
        if (excluded_move == 0 && !is_pv && !in_check && depth >= 5 && !is_mate_score(beta)) {
            int r_beta = std::min(beta + 200, TB_WIN_SCORE - 300);
            int r_depth = depth - 4;
            if (r_depth >= 1) {
                MoveList pc_list;
                MoveGen::generate_pseudo_legal(board, pc_list, true);
                int pc_scores[256];
                score_qs_moves(td, board, pc_list, tt_move, pc_scores);
                int see_thresh = std::max(1, r_beta - eval);
                if (NNUE::is_enabled()) see_thresh = std::max(1, see_thresh * 2 / 3);
                U64 pc_pinned = board.blockers_for_king(board.side_to_move);
                for (int i = 0; i < pc_list.count; i++) {
                    Move pm = pick_best_move(pc_list, pc_scores, i);
                    if (pm.flags() >= N_PROMO && pm.flags() < N_PROMO_CAP && pm.flags() != Q_PROMO) continue;
                    if (!see_ge(board, pm, see_thresh)) continue;
                    if (!board.is_legal(pm, 0ULL, pc_pinned)) continue;
                    Piece mp = board.piece_on(pm.from());
                    board.make_move(pm);
                    td.move_stack[ply + 1] = pm;
                    td.piece_stack[ply + 1] = mp;
                    int pc_score = -quiescence(td, board, -r_beta, -r_beta + 1, ply + 1);
                    if (pc_score >= r_beta) {
                        pc_score = -negamax(td, board, r_depth, ply + 1, -r_beta, -r_beta + 1, true, root_depth, !cut_node);
                    }
                    board.unmake_move(pm);
                    if (should_abort(td)) return 0;
                    if (pc_score >= r_beta) {
                        TT.store(board.hash_key, depth - 3, score_to_tt(r_beta, ply), TT_BETA, pm.move, raw_eval, tt_pv);
                        return r_beta;
                    }
                }
            }
        }

        int singular_extension = 0;
        if (singular_ext_on.load(std::memory_order_relaxed) && ply > 0 && depth >= 6
            && tt_move != 0 && excluded_move == 0 && tt_found && !is_mate_score(tt_score)
            && tt_depth >= depth - 3 && (tt_flag == TT_BETA || tt_flag == TT_EXACT)) {
            int r_depth = depth / 2;
            int margin = 2 * depth;
            int s_beta = tt_score - margin;
            
            uint16_t saved_k0 = td.killer_moves[ply][0];
            uint16_t saved_k1 = td.killer_moves[ply][1];
            int s_res = negamax(td, board, r_depth, ply, s_beta - 1, s_beta, false, root_depth, cut_node, tt_move);
            td.killer_moves[ply][0] = saved_k0;
            td.killer_moves[ply][1] = saved_k1;
            td.pv_len[ply] = 0;

            if (should_abort(td)) return 0;
            
            if (s_res < s_beta) {
                singular_extension = 1; // It is singular!
                if (!is_pv && s_res < s_beta - std::min(100, 2 * depth)) {
                    singular_extension = 2; // Double extension
                }
            } else if (!is_pv && s_res >= beta && !is_mate_score(s_res)) {
                return s_res;
            } else if (!is_pv && tt_score >= beta) {
                singular_extension = -1; // Negative extension
            }
        }

        MovePicker picker(td, board, tt_move, ply, in_check);
        bool tt_is_capture = false;
        if (tt_move != 0) {
            Move tm(tt_move);
            tt_is_capture = (tm.flags() == CAPTURE || tm.flags() == EP_CAPTURE || tm.flags() >= N_PROMO_CAP);
        }

        int legal_moves = 0;
        int quiet_moves = 0;
        int best_score = -INF;
        uint16_t best_move = 0;
        
        uint16_t quiet_searched[64];
        int num_quiet_searched = 0;
        uint16_t captures_searched[64];
        int num_captures_searched = 0;
        Color stm = board.side_to_move;
        U64 node_checkers = in_check ? board.checkers_for(stm) : 0ULL;
        U64 node_pinned = board.blockers_for_king(stm);
        
        Move m;
        while ((m = picker.next()).move != 0) {
            if (m.move == excluded_move) continue;
            if (!board.is_legal(m, node_checkers, node_pinned)) continue;

            bool is_capture = (m.flags() == CAPTURE || m.flags() == EP_CAPTURE || m.flags() >= N_PROMO_CAP);
            bool is_quiet_underpromo = (m.flags() >= N_PROMO && m.flags() < Q_PROMO);
            bool is_quiet = (m.flags() == QUIET || m.flags() == DOUBLE_PAWN || m.flags() == KING_CASTLE || m.flags() == QUEEN_CASTLE);
            bool is_reducible_quiet = is_quiet || is_quiet_underpromo;
            bool gives_check = board.gives_check(m);

            if (!is_pv && !in_check && !gives_check && legal_moves > 0 && !is_mate_score(alpha)) {
                if (is_reducible_quiet) {
                    if (depth <= 5) {
                        int lmp_threshold = (3 + depth * depth) / (improving ? 1 : 2);
                        if (improving && improving_bonus_on.load(std::memory_order_relaxed)) lmp_threshold += 2 + depth;
                        if (tt_pv) lmp_threshold += 2 + depth;
                        if (quiet_moves >= lmp_threshold) {
                            picker.skip_sort = true;
                            continue;
                        }

                        int futility_margin = 90 * depth;
                        if (improving && improving_bonus_on.load(std::memory_order_relaxed)) futility_margin += 60;
                        if (tt_pv) futility_margin += 40 * depth;
                        if (eval + futility_margin <= alpha) {
                            picker.skip_sort = true;
                            continue;
                        }
                    }
                    if (depth <= 4) {
                        int hist = get_quiet_history(td, board, m, ply);
                        if (hist < -4500 * depth) continue;
                        if (!see_ge(board, m, -50 * depth)) continue;
                    }
                } else if (is_capture && depth <= 6 && picker.stage_yielded != MovePicker::STAGE_TT && picker.stage_yielded != MovePicker::STAGE_GOOD_CAPTURES) {
                    if (!see_ge(board, m, -110 * depth)) continue;
                }
            }

            int move_quiet_hist = is_reducible_quiet ? get_quiet_history(td, board, m, ply) : 0;
            int move_cap_hist = 0;
            if (is_capture) {
                Piece cap_att = board.piece_on(m.from());
                Piece cap_vic = board.piece_on(m.to());
                if (cap_vic == EMPTY_PIECE) cap_vic = W_PAWN;
                move_cap_hist = td.capture_history[cap_att][m.to()][piece_type(cap_vic)];
            }
            bool check_ext_ok = gives_check && (is_pv || (non_pv_check_ext.load(std::memory_order_relaxed) &&
                ((picker.stage_yielded == MovePicker::STAGE_GOOD_CAPTURES) || see_ge(board, m, 0))));
            bool is_bad_cap = is_capture && (picker.stage_yielded == MovePicker::STAGE_BAD_CAPTURES || move_cap_hist < 0);

            Piece moved_piece = board.piece_on(m.from());
            board.make_move(m);
            TT.prefetch(board.hash_key);
            td.move_stack[ply + 1] = m; // record for countermove/continuation history at the child node
            td.piece_stack[ply + 1] = moved_piece;
            legal_moves++;
            if (is_reducible_quiet) {
                quiet_moves++;
            }

            int extension = 0;
            if (m.move == tt_move) extension += singular_extension;
            if (check_ext_ok) {
                extension = std::max(extension, 1);
            } else if (!gives_check && piece_type(board.piece_on(m.to())) == PAWN) {
                int r = m.to() / 8;
                if (r == 6 || r == 1) {
                    if (is_pv) extension = std::max(extension, 1);
                }
            }
            // Recapture extension on PV: see the full exchange
            if (is_pv && extension == 0 && is_capture && ply > 0) {
                Move prev = td.move_stack[ply];
                if (prev.move != 0 && m.to() == prev.to()) {
                    extension = 1;
                }
            }
            if (extension > 0 && ply >= root_depth + 4) {
                extension = 0;
            }

            if (is_quiet && num_quiet_searched < 64) {
                quiet_searched[num_quiet_searched++] = m.move;
            } else if (is_capture && num_captures_searched < 64) {
                captures_searched[num_captures_searched++] = m.move;
            }

            uint64_t nodes_before = (ply == 0 && td.thread_id == 0) ? td.local_nodes : 0;
            int score;
            
            if (legal_moves == 1) {
                score = -negamax(td, board, depth - 1 + extension, ply + 1, -beta, -alpha, true, root_depth, is_pv ? false : !cut_node);
            } else {
                int R = 0;
                if (depth >= 3 && !gives_check && !is_mate_score(alpha)) {
                    if (!in_check && is_reducible_quiet) {
                        int r = LMR[std::min(63, depth)][std::min(63, legal_moves)];
                        if (!is_pv) {
                            r += 1024;
                            if (!improving && improving_bonus_on.load(std::memory_order_relaxed)) r += 768;
                        }
                        if (tt_pv) r -= 1024;
                        if (cut_node) r += 1536;
                        if (tt_is_capture) r += 768;
                        if (m.move == td.killer_moves[ply][0]) r -= 2048;
                        else if (m.move == td.killer_moves[ply][1] || m.move == picker.cm) r -= 1024;
                        r -= std::clamp(move_quiet_hist * 1024 / 10240, -2560, 2560);

                        int max_r = std::max(0, depth - 2 + extension);
                        R = std::clamp((r + 512) >> 10, 0, max_r);
                    } else if (in_check && is_reducible_quiet && legal_moves >= 3 && m.move != td.killer_moves[ply][0]) {
                        int r = LMR[std::min(63, depth)][std::min(63, legal_moves)] / 2;
                        if (!is_pv) r += 512;
                        if (tt_pv) r -= 512;
                        if (cut_node) r += 768;
                        r -= std::clamp(move_quiet_hist * 512 / 10240, -1024, 1024);

                        int max_r = std::max(0, depth - 2 + extension);
                        R = std::clamp((r + 512) >> 10, 0, max_r);
                    } else if (is_bad_cap && !in_check) {
                        int r = LMR[std::min(63, depth)][std::min(63, legal_moves)] / 2;
                        if (!is_pv) r += 1024;
                        if (tt_pv) r -= 1024;
                        if (cut_node) r += 1024;
                        r -= std::clamp(move_cap_hist * 1024 / 4096, -1024, 1024);

                        int max_r = std::max(0, depth - 2 + extension);
                        R = std::clamp((r + 512) >> 10, 0, max_r);
                    }
                }
                
                score = -negamax(td, board, depth - 1 + extension - R, ply + 1, -alpha - 1, -alpha, true, root_depth, true);
                
                if (score > alpha) {
                    if (R > 0) {
                        int research_d = depth - 1 + extension
                                       + (score > best_score + 55 + 4 * depth ? 1 : 0)
                                       - (score < best_score + depth ? 1 : 0);
                        research_d = std::max(1, research_d);
                        score = -negamax(td, board, research_d, ply + 1, -alpha - 1, -alpha, true, root_depth, !cut_node);
                    }
                    if (score > alpha && is_pv) {
                        score = -negamax(td, board, depth - 1 + extension, ply + 1, -beta, -alpha, true, root_depth, false);
                    }
                }
            }

            board.unmake_move(m);

            if (ply == 0 && td.thread_id == 0) {
                uint64_t move_nodes = td.local_nodes - nodes_before;
                int idx = -1;
                for (int ri = 0; ri < td.num_root_moves; ri++) {
                    if (td.root_moves[ri] == m.move) { idx = ri; break; }
                }
                if (idx == -1 && td.num_root_moves < 256) {
                    idx = td.num_root_moves++;
                    td.root_moves[idx] = m.move;
                    td.root_move_nodes[idx] = 0;
                }
                if (idx != -1) {
                    td.root_move_nodes[idx] += move_nodes;
                }
            }

            if (should_abort(td)) return 0;

            if (score > best_score) {
                best_score = score;
                best_move = m.move;
                if (score > alpha) {
                    alpha = score;
                    td.pv[ply][0] = m;
                    std::memcpy(&td.pv[ply][1], &td.pv[ply + 1][0], td.pv_len[ply + 1] * sizeof(Move));
                    td.pv_len[ply] = td.pv_len[ply + 1] + 1;

                    if (ply == 0) {
                        bool keep_completed_mate = (td.last_best_score >= MATE - 200) && (score < td.last_best_score);
                        if (!keep_completed_mate) {
                            td.best_move = m.move;
                            td.best_score = score;
                            std::memcpy(td.best_pv, td.pv[0], td.pv_len[0] * sizeof(Move));
                            td.best_pv_len = td.pv_len[0];
                        }
                    }
                    if (alpha >= beta) {
                        int bonus = std::min(2048, std::max(1, 280 * depth - 200));
                        if (is_quiet) {
                            if (m.move != td.killer_moves[ply][0]) {
                                td.killer_moves[ply][1] = td.killer_moves[ply][0];
                                td.killer_moves[ply][0] = m.move;
                            }
                            
                            int v = td.history[stm][m.from()][m.to()];
                            td.history[stm][m.from()][m.to()] = static_cast<int16_t>(v + bonus - v * std::abs(bonus) / 16384);
                            
                            for (int qi = 0; qi < num_quiet_searched; qi++) {
                                Move qm(quiet_searched[qi]);
                                if (qm.move != m.move) {
                                    int qv = td.history[stm][qm.from()][qm.to()];
                                    td.history[stm][qm.from()][qm.to()] = static_cast<int16_t>(qv - bonus - qv * std::abs(bonus) / 16384);
                                }
                            }

                            auto update_cont = [&](int stack_idx) {
                                Move pm = td.move_stack[stack_idx];
                                Piece pp = td.piece_stack[stack_idx];
                                if (pm.move != 0 && pp != EMPTY_PIECE) {
                                    Square p_to = pm.to();
                                    Piece curr_piece = board.piece_on(m.from());
                                    int cv = td.cont_history[pp][p_to][curr_piece][m.to()];
                                    td.cont_history[pp][p_to][curr_piece][m.to()] = static_cast<int16_t>(cv + bonus - cv * std::abs(bonus) / 16384);

                                    for (int qi = 0; qi < num_quiet_searched; qi++) {
                                        Move qm(quiet_searched[qi]);
                                        if (qm.move != m.move) {
                                            Piece qm_piece = board.piece_on(qm.from());
                                            int qcv = td.cont_history[pp][p_to][qm_piece][qm.to()];
                                            td.cont_history[pp][p_to][qm_piece][qm.to()] = static_cast<int16_t>(qcv - bonus - qcv * std::abs(bonus) / 16384);
                                        }
                                    }
                                }
                            };

                            if (ply > 0) {
                                Move prev_move = td.move_stack[ply];
                                Piece prev_piece = td.piece_stack[ply];
                                if (prev_move.move != 0 && prev_piece != EMPTY_PIECE) {
                                    td.countermove[prev_piece][prev_move.to()] = m.move;
                                }
                                update_cont(ply);
                            }
                            if (ply > 1) {
                                update_cont(ply - 1);
                            }
                            if (ply > 3) {
                                update_cont(ply - 3);
                            }
                            if (ply > 5) {
                                update_cont(ply - 5);
                            }
                        } else if (is_capture) {
                            Piece attacker = board.piece_on(m.from());
                            Piece victim = board.piece_on(m.to());
                            if (victim == EMPTY_PIECE) victim = W_PAWN; // en passant

                            int v = td.capture_history[attacker][m.to()][piece_type(victim)];
                            td.capture_history[attacker][m.to()][piece_type(victim)] = static_cast<int16_t>(v + bonus - v * std::abs(bonus) / 16384);
                        }

                        for (int ci = 0; ci < num_captures_searched; ci++) {
                            Move cm(captures_searched[ci]);
                            if (cm.move != m.move) {
                                Piece cm_attacker = board.piece_on(cm.from());
                                Piece cm_victim = board.piece_on(cm.to());
                                if (cm_victim == EMPTY_PIECE) cm_victim = W_PAWN;
                                int cv = td.capture_history[cm_attacker][cm.to()][piece_type(cm_victim)];
                                td.capture_history[cm_attacker][cm.to()][piece_type(cm_victim)] = static_cast<int16_t>(cv - bonus - cv * std::abs(bonus) / 16384);
                            }
                        }
                        break;
                    }
                }
            }
        }

        if (legal_moves == 0) {
            if (excluded_move != 0) return alpha;
            int score = in_check ? -MATE + ply : 0;
            TT.store(board.hash_key, depth, score_to_tt(score, ply), TT_EXACT, 0, in_check ? TT_NO_EVAL : raw_eval, tt_pv);
            return score;
        }

        if (best_score == -INF) {
            return original_alpha;
        }

        if (excluded_move == 0) {
            TTFlag flag = TT_EXACT;
            if (best_score <= original_alpha) flag = TT_ALPHA;
            else if (best_score >= beta) flag = TT_BETA;

            if (!in_check && !is_mate_score(best_score)) {
                Move bm(best_move);
                bool bm_tactical = (best_move != 0) && (bm.flags() == CAPTURE || bm.flags() == EP_CAPTURE || bm.flags() >= N_PROMO);
                if (!bm_tactical &&
                    (flag == TT_EXACT || (flag == TT_BETA && best_score > scaled_eval) || (flag == TT_ALPHA && best_score < scaled_eval))) {
                    int diff = std::clamp(best_score - scaled_eval, -256, 256);
                    int w = std::min(depth + 1, 16);
                    auto update_corr = [&](int16_t& entry) {
                        int updated = (entry * (256 - w) + diff * 64 * w) / 256;
                        entry = static_cast<int16_t>(std::clamp(updated, -8192, 8192));
                    };
                    update_corr(td.pawn_corr_hist[board.side_to_move][board.pawn_key & 16383]);
                    update_corr(td.non_pawn_corr_hist[board.side_to_move][WHITE][board.non_pawn_key[WHITE] & 16383]);
                    update_corr(td.non_pawn_corr_hist[board.side_to_move][BLACK][board.non_pawn_key[BLACK] & 16383]);
                    update_corr(td.minor_corr_hist[board.side_to_move][board.minor_key & 16383]);
                    if (ply > 0 && td.move_stack[ply].move != 0 && td.piece_stack[ply] != EMPTY_PIECE) {
                        update_corr(td.cont_corr_hist[td.piece_stack[ply]][td.move_stack[ply].to()]);
                    }
                }
            }

            TT.store(board.hash_key, depth, score_to_tt(best_score, ply), flag, (flag == TT_ALPHA) ? 0 : best_move, in_check ? TT_NO_EVAL : raw_eval, tt_pv);
        }

        return best_score;
    }

    void run_worker(int thread_id, const Board& board, int depth_limit, int soft_time_ms) {
        ThreadData& td = get_thread_data(thread_id);
        td.sel_depth = 0;
        td.local_nodes = 0;
        td.reported_nodes.store(0, std::memory_order_relaxed);
        td.pv_len[0] = 0;
        td.best_pv_len = 0;
        td.completed_depth = 0;
        td.best_score = 0;
        td.best_move = 0;
        td.last_best_score = -INF;
        td.last_best_move = 0;
        td.last_best_pv_len = 0;

        td.thread_board.copy_from(board);
        Board& thread_board = td.thread_board;
        int best_score = 0;
        int prev_iter_score = 0;
        uint16_t prev_best_move = 0;
        double best_move_changes = 0.0;
        int average_score = -INF;
        int64_t mean_squared_score = -int64_t(INF) * INF;
        uint64_t prev_iter_nodes = 0;
        uint64_t total_effort = 0;

        static constexpr int skipSize[20]  = { 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4 };
        static constexpr int skipPhase[20] = { 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7 };

        for (int d = 1; d <= depth_limit; d++) {
            if (thread_id == 0) {
                abort_allowed.store(d >= 2, std::memory_order_relaxed);
                if (!is_pondering.load(std::memory_order_acquire) && d > 1 && max_time_ms > 0) {
                    long long now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                    long long elapsed_ms = (now_ns - start_time_ns.load(std::memory_order_relaxed)) / 1000000LL;
                    if (elapsed_ms >= effective_soft_ms.load(std::memory_order_relaxed)) {
                        break;
                    }
                }
            } else {
                if (d > 1 && d < depth_limit) {
                    if (((d + skipPhase[thread_id % 20]) / skipSize[thread_id % 20]) % 2 != 0) {
                        continue;
                    }
                }
            }
            if (should_abort(td)) break;

            int alpha = -INF;
            int beta = INF;
            int delta = 5 + (thread_id % 8) + static_cast<int>(std::min<int64_t>(INF, std::abs(mean_squared_score) / 2800));
            
            if (d >= 4 && average_score != -INF) {
                alpha = std::max(-INF, average_score - delta);
                beta = std::min(INF, average_score + delta);
            }
            
            if (thread_id == 0) {
                td.num_root_moves = 0;
            }

            int failed_high_cnt = 0;
            int adjusted_depth = d;
            int score = 0;
            while (true) {
                adjusted_depth = std::max(1, d - failed_high_cnt);
                score = negamax(td, thread_board, adjusted_depth, 0, alpha, beta, true, d, false);
                if (should_abort(td)) break;
                if (alpha == -INF && beta == INF) break;
                
                if (score <= alpha) {
                    beta = alpha;
                    alpha = (delta >= 500 || score <= -MATE + 200) ? -INF : std::max(-INF, score - delta);
                    failed_high_cnt = 0;
                } else if (score >= beta) {
                    alpha = std::max(beta - delta, alpha);
                    beta = (delta >= 500 || score >= MATE - 200) ? INF : std::min(INF, score + delta);
                    ++failed_high_cnt;
                } else {
                    break;
                }
                delta += std::max(1, 49 * delta / 128);
            }
            if (should_abort(td)) {
                bool aborted_loss = (td.best_score <= -MATE + 200);
                bool forgotten_mate = (td.last_best_score >= MATE - 200) && (td.best_score < td.last_best_score);
                if ((aborted_loss || forgotten_mate) && td.last_best_move != 0) {
                    td.best_move = td.last_best_move;
                    td.best_score = td.last_best_score;
                    std::memcpy(td.best_pv, td.last_best_pv, td.last_best_pv_len * sizeof(Move));
                    td.best_pv_len = td.last_best_pv_len;
                }
                break;
            }

            bool forgotten_mate = (td.last_best_score >= MATE - 200) && (score < MATE - 200) && (adjusted_depth < d);
            if (forgotten_mate && td.last_best_move != 0) {
                score = td.last_best_score;
                td.best_move = td.last_best_move;
                td.best_score = td.last_best_score;
                std::memcpy(td.best_pv, td.last_best_pv, td.last_best_pv_len * sizeof(Move));
                td.best_pv_len = td.last_best_pv_len;
            }

            uint64_t iter_nodes = td.local_nodes - prev_iter_nodes;
            prev_iter_nodes = td.local_nodes;
            uint64_t previous_effort = std::max<uint64_t>(1, total_effort);
            total_effort += iter_nodes;
            uint64_t w = std::clamp((32 * iter_nodes * 2) / (iter_nodes * 2 + 3 * previous_effort), uint64_t(12), uint64_t(24));
            uint64_t w_mss = std::min(w, uint64_t(16));
            int64_t v2 = int64_t(score) * std::abs(score);
            if (average_score == -INF) {
                average_score = score;
            } else {
                average_score = static_cast<int>((int64_t(score) * int64_t(w) + int64_t(average_score) * int64_t(32 - w)) / 32);
            }
            if (mean_squared_score == -int64_t(INF) * INF) {
                mean_squared_score = v2;
            } else {
                mean_squared_score = (v2 * int64_t(w_mss) + mean_squared_score * int64_t(32 - w_mss)) / 32;
            }
            
            prev_iter_score = best_score;
            best_score = score;
            
            uint16_t current_best = 0;
            if (forgotten_mate && td.last_best_move != 0) {
                current_best = td.last_best_move;
            } else if (td.pv_len[0] > 0) {
                current_best = td.pv[0][0].move;
            } else {
                uint16_t tt_m = TT.probe_move(thread_board.hash_key);
                if (tt_m != 0 && thread_board.is_pseudo_legal(tt_m) && thread_board.is_legal(Move(tt_m))) {
                    current_best = tt_m;
                }
            }
            if (current_best != 0) {
                td.completed_depth = d;
                td.best_score = best_score;
                td.best_move = current_best;
                if (!forgotten_mate) {
                    if (td.pv_len[0] > 0 && td.pv[0][0].move == current_best) {
                        std::memcpy(td.best_pv, td.pv[0], td.pv_len[0] * sizeof(Move));
                        td.best_pv_len = td.pv_len[0];
                    } else {
                        td.best_pv[0] = Move(current_best);
                        td.best_pv_len = 1;
                    }
                    td.last_best_move = td.best_move;
                    td.last_best_score = td.best_score;
                    std::memcpy(td.last_best_pv, td.best_pv, td.best_pv_len * sizeof(Move));
                    td.last_best_pv_len = td.best_pv_len;
                }
            }

            if (thread_id == 0) {
                td.reported_nodes.store(td.local_nodes, std::memory_order_relaxed);
                auto now = std::chrono::steady_clock::now();
                auto elapsed_ms = std::max(1LL, (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count());
                uint64_t total_nodes = get_total_nodes();
                uint64_t nps = (total_nodes * 1000) / elapsed_ms;

                if (!silent_info) {
                    std::cout << "info depth " << d << " seldepth " << td.sel_depth << " ";
                    if (best_score >= MATE - 100) {
                        std::cout << "score mate " << (MATE - best_score + 1) / 2;
                    } else if (best_score <= -MATE + 100) {
                        std::cout << "score mate " << (-MATE - best_score) / 2;
                    } else {
                        std::cout << "score cp " << best_score;
                    }
                    std::cout << " nodes " << total_nodes << " nps " << nps
                              << " hashfull " << TT.hashfull()
                              << " time " << elapsed_ms << " pv ";
                }
                
                if (current_best != 0) {
                    if (max_time_ms > 0 && soft_time_ms < max_time_ms && d >= 4) {
                        best_move_changes *= 0.5;
                        if (prev_best_move != 0 && current_best != prev_best_move) {
                            best_move_changes += 1.0;
                        }

                        double effort = 1.0;
                        if (d >= 5) {
                            uint64_t total_iter_nodes = 0;
                            uint64_t best_iter_nodes = 0;
                            for (int ri = 0; ri < td.num_root_moves; ri++) {
                                total_iter_nodes += td.root_move_nodes[ri];
                                if (td.root_moves[ri] == current_best) {
                                    best_iter_nodes = td.root_move_nodes[ri];
                                }
                            }
                            if (total_iter_nodes > 0) {
                                double best_frac = static_cast<double>(best_iter_nodes) / static_cast<double>(total_iter_nodes);
                                effort = 1.52 - 1.12 * best_frac;
                            }
                        }

                        double falling = 1.0;
                        if (!is_mate_score(best_score)) {
                            falling = std::clamp(1.0 + static_cast<double>(prev_iter_score - best_score) / 100.0, 0.85, 1.50);
                        }

                        double instability = 1.0 + 0.12 * best_move_changes;
                        int min_soft = std::max(1, soft_time_ms / 3);
                        int target_soft = std::clamp(
                            static_cast<int>(soft_time_ms * effort * falling * instability),
                            min_soft,
                            max_time_ms
                        );
                        effective_soft_ms.store(target_soft, std::memory_order_relaxed);
                    }
                    prev_best_move = current_best;
                }

                if (!silent_info) {
                    for (int i = 0; i < td.pv_len[0]; i++) {
                        std::cout << move_to_uci(td.pv[0][i]) << " ";
                    }
                    std::cout << std::endl;
                }
            }
        }
        td.reported_nodes.store(td.local_nodes, std::memory_order_relaxed);
    }

    void start_search(const Board& board, int depth_limit, int hard_time_ms, int soft_time_ms, int num_threads, long long node_limit, bool infinite) {
        init_LMR();
        silent_info = false;
        abort_allowed.store(false, std::memory_order_relaxed);
        
        if (!infinite && !is_pondering.load(std::memory_order_acquire) && own_book.load()) {
            ThreadData& td0 = get_thread_data(0);
            td0.thread_board.copy_from(board);
            uint16_t book_move = Book::get_move(td0.thread_board);
            if (book_move != 0) {
                Move m(book_move);
                std::cout << "bestmove " << move_to_uci(m) << std::endl;
                return;
            }
        }

        start_time = std::chrono::steady_clock::now();
        start_time_ns.store(start_time.time_since_epoch().count(), std::memory_order_release);
        tb_needs_lock = (num_threads > 1);
        max_time_ms = hard_time_ms;
        max_nodes = node_limit;
        effective_soft_ms.store(soft_time_ms, std::memory_order_relaxed);

        int piece_count = board.total_pieces;
        if (!infinite && !is_pondering.load(std::memory_order_acquire) && (unsigned)piece_count <= TB_LARGEST && board.castle_rights == 0) {
            uint64_t _white = board.colors[WHITE];
            uint64_t _black = board.colors[BLACK];
            uint64_t _kings = board.pieces[KING] | board.pieces[KING+6];
            uint64_t _queens = board.pieces[QUEEN] | board.pieces[QUEEN+6];
            uint64_t _rooks = board.pieces[ROOK] | board.pieces[ROOK+6];
            uint64_t _bishops = board.pieces[BISHOP] | board.pieces[BISHOP+6];
            uint64_t _knights = board.pieces[KNIGHT] | board.pieces[KNIGHT+6];
            uint64_t _pawns = board.pieces[PAWN] | board.pieces[PAWN+6];
            unsigned _ep = (board.en_passant != 64) ? board.en_passant : 0;
            bool _turn = (board.side_to_move == WHITE);
            unsigned results[200];
            unsigned tb_res = tb_probe_root(_white, _black, _kings, _queens, _rooks, _bishops, _knights, _pawns, board.half_moves, 0, _ep, _turn, results);
            if (tb_res != 0xFFFFFFFF) {
                unsigned move = tb_res;
                unsigned from = TB_GET_FROM(move);
                unsigned to = TB_GET_TO(move);
                if (from != to) {
                    unsigned wdl = TB_GET_WDL(move);
                    unsigned promotes = TB_GET_PROMOTES(move);
                    uint16_t promo_flag = QUIET;
                    if (promotes == TB_PROMOTES_QUEEN) promo_flag = Q_PROMO;
                    else if (promotes == TB_PROMOTES_ROOK) promo_flag = R_PROMO;
                    else if (promotes == TB_PROMOTES_BISHOP) promo_flag = B_PROMO;
                    else if (promotes == TB_PROMOTES_KNIGHT) promo_flag = N_PROMO;
                    Move m(static_cast<Square>(from), static_cast<Square>(to), promo_flag);

                    bool tb_ok = true;
                    if (wdl == TB_WIN) {
                        ThreadData& td0 = get_thread_data(0);
                        td0.thread_board.copy_from(board);
                        MoveList legal;
                        MoveGen::generate_pseudo_legal(td0.thread_board, legal, false);
                        Move matched_move(0);
                        for (int i = 0; i < legal.count; ++i) {
                            Move lm = legal.moves[i];
                            if (lm.from() == static_cast<Square>(from) && lm.to() == static_cast<Square>(to)) {
                                uint16_t lf = lm.flags();
                                if (promotes == 0) {
                                    if (lf < N_PROMO) { matched_move = lm; break; }
                                } else if (lf >= N_PROMO && (lf & 3) == (promo_flag & 3)) {
                                    matched_move = lm;
                                    break;
                                }
                            }
                        }
                        if (matched_move.move != 0) {
                            td0.thread_board.make_move(matched_move);
                            int end = std::max(0, td0.thread_board.state_ply - td0.thread_board.half_moves);
                            int rep_count = 0;
                            for (int i = td0.thread_board.state_ply - 2; i >= end; i -= 2) {
                                if (td0.thread_board.state_history[i].hash == td0.thread_board.hash_key) {
                                    rep_count++;
                                    if (rep_count >= 2) {
                                        tb_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    if (tb_ok) {
                        int tb_cp = 0;
                        if (wdl == TB_WIN) tb_cp = 20000;
                        else if (wdl == TB_CURSED_WIN) tb_cp = 1;
                        else if (wdl == TB_BLESSED_LOSS) tb_cp = -1;
                        else if (wdl == TB_LOSS) tb_cp = -20000;
                        std::cout << "info string Syzygy TB hit!" << std::endl;
                        std::cout << "info depth 1 seldepth 1 score cp " << tb_cp
                                  << " nodes 1 nps 1000 time 1 pv " << move_to_uci(m) << std::endl;
                        std::cout << "bestmove " << move_to_uci(m) << std::endl;
                        return;
                    }
                }
            }
        }

        TT.new_search();

        if (NNUE::is_enabled()) {
            board.ensure_accumulator();
        }

        // Ensure persistent worker threads exist
        get_thread_data(num_threads - 1);
        {
            std::lock_guard<std::mutex> lk(pool_mutex);
            int n_threads = std::min(num_threads, 128);
            active_num_threads = n_threads;
            for (int i = 0; i < n_threads; i++) {
                active_tds[i] = thread_pool[i].get();
                active_tds[i]->reported_nodes.store(0, std::memory_order_relaxed);
            }
            if (num_threads > 1) {
                for (int i = 1; i < num_threads; i++) {
                    if (!thread_pool[i]->os_thread.joinable()) {
                        thread_pool[i]->os_thread = std::thread(worker_loop, i);
                    }
                }
                root_board_ptr = &board;
                root_depth_limit = depth_limit;
                root_soft_time_ms = soft_time_ms;
                target_threads = num_threads;
                active_workers = num_threads - 1;
                search_gen++;
            }
        }
        if (num_threads > 1) {
            cv_start.notify_all();
        }

        run_worker(0, board, depth_limit, soft_time_ms);

        if (infinite || is_pondering.load(std::memory_order_acquire)) {
            while ((infinite || is_pondering.load(std::memory_order_acquire)) && !time_over.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }

        abort_allowed.store(true, std::memory_order_relaxed);
        time_over.store(true, std::memory_order_relaxed);

        if (num_threads > 1) {
            std::unique_lock<std::mutex> lk(pool_mutex);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
        }

        // Best-Thread Voting across all threads (depth-gated to avoid shallow outliers)
        ThreadData& td0 = get_thread_data(0);
        ThreadData* best_td = &td0;
        if (num_threads > 1) {
            int n_threads = std::min(num_threads, 128);
            ThreadData* tds[128]{};
            {
                std::lock_guard<std::mutex> lk(pool_mutex);
                for (int i = 0; i < n_threads; i++) {
                    tds[i] = (i < static_cast<int>(thread_pool.size())) ? thread_pool[i].get() : nullptr;
                }
            }

            int max_depth = 0;
            for (int i = 0; i < n_threads; i++) {
                ThreadData* tdi = tds[i];
                if (tdi && tdi->completed_depth > max_depth && tdi->best_move != 0) {
                    max_depth = tdi->completed_depth;
                }
            }
            int min_vote_depth = std::max(1, max_depth - 2);
            if (td0.completed_depth > 0 && td0.best_move != 0) {
                min_vote_depth = std::min(min_vote_depth, td0.completed_depth);
            }

            int min_score = INF;
            for (int i = 0; i < n_threads; i++) {
                ThreadData* tdi = tds[i];
                if (tdi && tdi->completed_depth >= min_vote_depth && tdi->best_move != 0 && tdi->best_score > -MATE + 100) {
                    min_score = std::min(min_score, tdi->best_score);
                }
            }
            if (min_score == INF) min_score = 0;

            long long thread_votes[128]{};
            for (int i = 0; i < n_threads; i++) {
                ThreadData* tdi = tds[i];
                if (!tdi || tdi->completed_depth < min_vote_depth || tdi->best_move == 0 || tdi->best_score <= -MATE + 100) continue;
                for (int j = 0; j < n_threads; j++) {
                    ThreadData* tdj = tds[j];
                    if (tdj && tdj->completed_depth >= min_vote_depth && tdj->best_score > -MATE + 100 && tdj->best_move == tdi->best_move) {
                        thread_votes[i] += static_cast<long long>(tdj->best_score - min_score + 14) * tdj->completed_depth;
                    }
                }
            }

            best_td = nullptr;
            long long best_vote = -1;
            for (int i = 0; i < n_threads; i++) {
                ThreadData* tdi = tds[i];
                if (!tdi || tdi->completed_depth == 0 || tdi->best_move == 0) continue;
                if (tdi->completed_depth < min_vote_depth && tdi->best_score < MATE - 100) continue;
                if (!best_td) {
                    best_td = tdi;
                    best_vote = thread_votes[i];
                    continue;
                }
                if (best_td->best_score >= MATE - 100) {
                    if (tdi->best_score > best_td->best_score) {
                        best_td = tdi;
                        best_vote = thread_votes[i];
                    }
                } else if (tdi->best_score >= MATE - 100) {
                    best_td = tdi;
                    best_vote = thread_votes[i];
                } else if (best_td->best_score <= -MATE + 100) {
                    if (tdi->best_score > best_td->best_score) {
                        best_td = tdi;
                        best_vote = thread_votes[i];
                    }
                } else if (tdi->best_score <= -MATE + 100) {
                    // keep best_td (not getting mated)
                } else {
                    long long v_new = thread_votes[i];
                    if (v_new > best_vote || (v_new == best_vote && (tdi->completed_depth > best_td->completed_depth ||
                        (tdi->completed_depth == best_td->completed_depth && tdi->best_score > best_td->best_score)))) {
                        best_td = tdi;
                        best_vote = v_new;
                    }
                }
            }
            if (!best_td) best_td = &td0;
        }

        if (best_td != &td0 && best_td->best_move != td0.best_move && best_td->completed_depth > 0) {
            auto now = std::chrono::steady_clock::now();
            auto elapsed_ms = std::max(1LL, (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count());
            uint64_t total_nodes = get_total_nodes();
            uint64_t nps = (total_nodes * 1000) / elapsed_ms;
            std::cout << "info depth " << best_td->completed_depth << " seldepth " << best_td->sel_depth << " ";
            if (best_td->best_score >= MATE - 100) {
                std::cout << "score mate " << (MATE - best_td->best_score + 1) / 2;
            } else if (best_td->best_score <= -MATE + 100) {
                std::cout << "score mate " << (-MATE - best_td->best_score) / 2;
            } else {
                std::cout << "score cp " << best_td->best_score;
            }
            std::cout << " nodes " << total_nodes << " nps " << nps << " time " << elapsed_ms << " pv ";
            if (best_td->best_pv_len > 0 && best_td->best_pv[0].move == best_td->best_move) {
                for (int i = 0; i < best_td->best_pv_len; i++) {
                    std::cout << move_to_uci(best_td->best_pv[i]) << " ";
                }
            } else {
                std::cout << move_to_uci(Move(best_td->best_move));
            }
            std::cout << std::endl;
        }

        uint16_t best_move = best_td->best_move;
        if (best_move == 0) {
            uint16_t tt_m = TT.probe_move(board.hash_key);
            if (tt_m != 0) {
                Board& chk_board = td0.thread_board;
                MoveList list;
                MoveGen::generate_pseudo_legal(chk_board, list, false);
                for (int i = 0; i < list.count; i++) {
                    if (list.moves[i].move == tt_m) {
                        chk_board.make_move(list.moves[i]);
                        bool legal = !chk_board.is_in_check((chk_board.side_to_move == WHITE) ? BLACK : WHITE);
                        chk_board.unmake_move(list.moves[i]);
                        if (legal) best_move = tt_m;
                        break;
                    }
                }
            }
        }
        
        if (best_move == 0) {
            Board& fb_board = td0.thread_board;
            MoveList list;
            MoveGen::generate_pseudo_legal(fb_board, list, false);
            int max_score = -INF;
            bool aborted = time_over.load(std::memory_order_relaxed);
            for (int i = 0; i < list.count; i++) {
                fb_board.make_move(list.moves[i]);
                if (!fb_board.is_in_check((fb_board.side_to_move == WHITE) ? BLACK : WHITE)) {
                    if (aborted) {
                        best_move = list.moves[i].move;
                        fb_board.unmake_move(list.moves[i]);
                        break;
                    }
                    int score = -quiescence(td0, fb_board, -INF, INF, 1);
                    if (score > max_score || best_move == 0) {
                        max_score = score;
                        best_move = list.moves[i].move;
                    }
                }
                fb_board.unmake_move(list.moves[i]);
            }
        }

        Move m(best_move);
        std::cout << "bestmove " << move_to_uci(m) << std::endl;
    }

    uint64_t bench_search(const Board& board, int depth_limit) {
        init_LMR();
        TT.new_search();
        silent_info = true;
        abort_allowed.store(false, std::memory_order_relaxed);
        time_over.store(false, std::memory_order_relaxed);
        start_time = std::chrono::steady_clock::now();
        tb_needs_lock = false;
        max_time_ms = 0;
        max_nodes = 0;
        effective_soft_ms.store(0, std::memory_order_relaxed);

        ThreadData& td0 = get_thread_data(0);
        active_num_threads = 1;
        active_tds[0] = &td0;
        td0.reported_nodes.store(0, std::memory_order_relaxed);

        if (NNUE::is_enabled()) {
            board.ensure_accumulator();
        }
        run_worker(0, board, depth_limit, 0);
        silent_info = false;
        return td0.local_nodes;
    }

    uint64_t perft(Board& board, int depth) {
        if (depth == 0) return 1ULL;
        
        MoveList list;
        U64 checkers = board.checkers_for(board.side_to_move);
        if (checkers) {
            MoveGen::generate_evasions(board, list, false);
        } else {
            MoveGen::generate_pseudo_legal(board, list, false);
        }
        
        U64 pinned = board.blockers_for_king(board.side_to_move);
        uint64_t total = 0;
        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            if (!board.is_legal(m, checkers, pinned)) continue;
            if (depth == 1) {
                total++;
            } else {
                board.make_move(m);
                total += perft(board, depth - 1);
                board.unmake_move(m);
            }
        }
        return total;
    }
}
