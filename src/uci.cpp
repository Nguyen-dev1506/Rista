#include "uci.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include "board.h"
#include "search.h"
#ifdef TUNE_PARAMS
#include "tune.h"
#endif
#include "movegen.h"
#include "tt.h"
#include <iostream>
#include <string>
#include <sstream>
#include <thread>
#include <filesystem>
#include <functional>
#include "book.h"
#include "eval.h"
extern "C" {
#include "fathom/tbprobe.h"
}

namespace UCI {
    static std::string trim_str(const std::string& s) {
        size_t start = s.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return "";
        size_t end = s.find_last_not_of(" \t\r\n");
        return s.substr(start, end - start + 1);
    }

    Move parse_move(Board& board, const std::string& move_str) {
        MoveList list;
        MoveGen::generate_pseudo_legal(board, list, false);
        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            if (move_str == move_to_uci(m)) {
                if (board.is_legal(m)) return m;
                return Move();
            }
        }
        return Move();
    }

    static void run_bench(int depth, bool cold) {
        static const char* BENCH_FENS[16] = {
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "r1bqk2r/pp1n1ppp/2pbpn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 4 7",
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 1",
            "r2q1rk1/1pp2ppp/p1npbn2/2b1p3/4P3/1NNP1NP1/PPP1QPBP/R1B2RK1 w - - 0 10",
            "3r2k1/p1rq1pp1/1p1bpn1p/3p4/2PP4/1P2PN2/P2N1PPP/2RQ1RK1 w - - 0 1",
            "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 0 40",
            "8/5pk1/7p/3p1R2/p1p3P1/2P4P/r7/5K2 w - - 0 38",
            "4rrk1/1pp2ppp/p1p5/4P3/2P2P2/1P6/PB4PP/3RR1K1 w - - 0 22",
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/1P2PN2/PBPNBPPP/R2Q1RK1 w - - 0 8",
            "2b1k3/1p1p1p2/pP1P1P2/P1P5/8/8/6K1/8 w - - 0 1",
            "6k1/5p1p/4p1p1/3p4/3P4/4P1P1/5P1P/3Q2K1 w - - 0 1"
        };

        uint64_t total_nodes = 0;
        auto t0 = std::chrono::steady_clock::now();

        if (!cold) {
            TT.clear();
            Search::clear_history();
            Board b;
            for (size_t i = 0; i < 16; i++) {
                b.set_fen(BENCH_FENS[i]);
                uint64_t n = Search::bench_search(b, depth);
                total_nodes += n;
                std::cout << "Position " << (i + 1) << "/16: " << n << " nodes" << std::endl;
            }
        } else {
            int pos_count = 0;
            Board b;
            for (const char* fen : BENCH_FENS) {
                if (!b.set_fen(fen)) continue;
                for (int step = 0; step < 14; step++) {
                    TT.clear();
                    Search::clear_history();
                    for (auto& side : b.finny_table.entries) {
                        for (auto& entry : side) entry.gen = 0;
                    }
                    uint64_t n = Search::bench_search(b, depth);
                    total_nodes += n;
                    pos_count++;

                    MoveList list;
                    MoveGen::generate_pseudo_legal(b, list, false);
                    bool advanced = false;
                    int offset = (step * 7 + pos_count) % std::max(1, list.count);
                    for (int k = 0; k < list.count; k++) {
                        Move m = list.moves[(offset + k) % list.count];
                        b.make_move(m);
                        if (!b.is_in_check((b.side_to_move == WHITE) ? BLACK : WHITE)) {
                            advanced = true;
                            break;
                        }
                        b.unmake_move(m);
                    }
                    if (!advanced) break;
                }
            }
            std::cout << "Cold bench (" << pos_count << " positions, depth " << depth << ")" << std::endl;
        }

        auto t1 = std::chrono::steady_clock::now();
        long long elapsed_ms = std::max(1LL, (long long)std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
        uint64_t nps = (total_nodes * 1000ULL) / static_cast<uint64_t>(elapsed_ms);

        std::cout << "===========================" << std::endl;
        std::cout << "Total time (ms) : " << elapsed_ms << std::endl;
        std::cout << "Nodes searched  : " << total_nodes << std::endl;
        std::cout << "Nodes/second    : " << nps << std::endl;
    }

    void loop(const char* exe_path, int argc, char* argv[]) {
        Search::init_LMR();
        std::filesystem::path exe_dir = std::filesystem::absolute(exe_path).parent_path();
        std::filesystem::path syzygy_dir = exe_dir / "syzygy";
        tb_init(syzygy_dir.string().c_str());
        if (TB_LARGEST == 0) {
            tb_init("syzygy");
        }
        if (TB_LARGEST > 0) {
            std::cout << "info string Syzygy tablebases default loaded, largest: " << TB_LARGEST << std::endl;
        }
        
        std::filesystem::path nnue_path = exe_dir / "rista_768_k8_b8.nnue";
        if (!NNUE::init(nnue_path.string()) && !NNUE::init("rista_768_k8_b8.nnue")) {
            NNUE::init_embedded();
        }
        NNUE::set_enabled(NNUE::is_loaded());
        
        std::filesystem::path book_path = exe_dir / "books" / "book_small.bin";
        Book::init(book_path.string());
        if (!Book::is_loaded()) {
            std::cout << "info string Failed to load opening book, path: " << book_path.string() << "\n";
        }

        if (argc > 1 && std::string(argv[1]) == "bench") {
            int bench_depth = 12;
            bool cold = false;
            bool depth_set = false;
            for (int i = 2; i < argc; i++) {
                std::string arg = argv[i];
                if (arg == "cold") {
                    cold = true;
                } else {
                    try {
                        bench_depth = std::clamp(std::stoi(arg), 1, 32);
                        depth_set = true;
                    } catch (const std::exception&) { }
                }
            }
            if (cold && !depth_set) bench_depth = 7;
            run_bench(bench_depth, cold);
            Search::shutdown();
            return;
        }

        std::string line;
        Board board;
        int num_threads = 1;
        int move_overhead = 30;   // ms tru ra de bu do tre GUI/tien trinh
        double original_time_adjust = -1.0;
        std::thread search_thread;
        
        while (std::getline(std::cin, line)) {
            line = trim_str(line);
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string token;
            iss >> token;
            
            if (token == "uci") {
                std::cout << "id name Rista 8.0" << std::endl;
                std::cout << "id author Nguyen-dev1506" << std::endl;
                std::cout << "option name Hash type spin default 16 min 1 max 1024\n";
                std::cout << "option name Threads type spin default 1 min 1 max 128\n";
                std::cout << "option name Move Overhead type spin default 30 min 0 max 1000" << std::endl;
                std::cout << "option name OwnBook type check default true" << std::endl;
                std::cout << "option name NonPVCheckExt type check default true" << std::endl;
                std::cout << "option name ImprovingBonus type check default true" << std::endl;
                std::cout << "option name SingularExt type check default true" << std::endl;
                std::cout << "option name Use NNUE type check default " << (NNUE::is_loaded() ? "true" : "false") << std::endl;
                std::cout << "option name EvalFile type string default rista_768_k8_b8.nnue" << std::endl;
                std::cout << "option name SyzygyPath type string default <empty>" << std::endl;
#ifdef TUNE_PARAMS
                Tune::print_uci_options();
#endif
                std::cout << "uciok" << std::endl;
            } else if (token == "isready") {
                std::cout << "readyok" << std::endl;
            } else if (token == "setoption") {
                std::string name, value;
                iss >> token; // "name"
                if (token == "name") {
                    while (iss >> token) {
                        if (token == "value") break;
                        if (!name.empty()) name += " ";
                        name += token;
                    }
                    if (token == "value") {
                        std::getline(iss, value);
                        value = trim_str(value);
                    }
                }
                
                if (name == "Hash") {
                    try {
                        int hash_mb = std::stoi(value);
                        // FIX: truoc day khong kep gioi han, du option khai bao
                        // "min 1 max 1024". `setoption name Hash value 999999`
                        // -> TT.resize(999999) -> cap phat ~1TB -> engine bi
                        // OOM-kill (exit 137). Mot GUI gui sai la engine chet.
                        hash_mb = std::clamp(hash_mb, 1, 1024);
                        if (search_thread.joinable()) {
                            Search::time_over = true;
                            search_thread.join();
                        }
                        TT.resize(hash_mb);
                    } catch (const std::exception&) {
                        // invalid value for Hash, ignore
                    }
                } else if (name == "Threads") {
                    try {
                        int threads_val = std::stoi(value);
                        threads_val = std::clamp(threads_val, 1, 128);   // FIX: kep theo option da khai bao
                        if (search_thread.joinable()) {
                            Search::time_over = true;
                            search_thread.join();
                        }
                        num_threads = threads_val;
                    } catch (const std::exception&) {
                        // invalid value for Threads, ignore
                    }
                } else if (name == "Move Overhead") {
                    try {
                        move_overhead = std::clamp(std::stoi(value), 0, 1000);
                    } catch (const std::exception&) { }
                } else if (name == "OwnBook") {
                    Search::own_book = (value == "true");
                } else if (name == "NonPVCheckExt") {
                    Search::non_pv_check_ext = (value == "true");
                } else if (name == "ImprovingBonus") {
                    Search::improving_bonus_on = (value == "true");
                } else if (name == "SingularExt") {
                    Search::singular_ext_on = (value == "true");
                } else if (name == "Use NNUE") {
                    if (search_thread.joinable()) {
                        Search::time_over = true;
                        search_thread.join();
                    }
                    bool was_enabled = NNUE::is_enabled();
                    bool new_enabled = (value == "true");
                    NNUE::set_enabled(new_enabled);
                    if (NNUE::is_enabled() != was_enabled) {
                        TT.clear();
                    }
                    if (!NNUE::is_enabled()) {
                        board.recompute_hce();
                    }
                } else if (name == "EvalFile") {
                    if (!value.empty() && value != "<empty>") {
                        if (search_thread.joinable()) {
                            Search::time_over = true;
                            search_thread.join();
                        }
                        bool was_loaded = NNUE::is_loaded();
                        if (NNUE::init(value)) {
                            if (!was_loaded) {
                                NNUE::set_enabled(true);
                            }
                            TT.clear();
                        }
                    }
                } else if (name == "SyzygyPath") {
                    if (search_thread.joinable()) {
                        Search::time_over = true;
                        search_thread.join();
                    }
                    if (value.empty() || value == "<empty>") {
                        tb_init("");
                        std::cout << "info string Syzygy tablebases cleared\n";
                    } else {
                        tb_init(value.c_str());
                        if (TB_LARGEST > 0) {
                            std::cout << "info string Syzygy tablebases loaded, largest: " << TB_LARGEST << "\n";
                        } else {
                            std::cout << "info string Syzygy tablebases not found or invalid\n";
                        }
                    }
#ifdef TUNE_PARAMS
                } else {
                    try {
                        Tune::set_option(name, std::stoi(value));
                    } catch (const std::exception&) {
                        // invalid integer value for tune option, ignore
                    }
#endif
                }
            } else if (token == "ucinewgame") {
                if (search_thread.joinable()) {
                    Search::time_over = true;
                    search_thread.join();
                }
                TT.clear();
                Search::clear_history();
                original_time_adjust = -1.0;
            } else if (token == "position") {
                if (search_thread.joinable()) {
                    Search::time_over = true;
                    search_thread.join();
                }
                std::string pos_type;
                iss >> pos_type;
                bool fen_ok = true;
                if (pos_type == "startpos") {
                    board.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
                    iss >> token; // "moves"
                } else if (pos_type == "fen") {
                    std::string fen = "";
                    bool hit_moves = false;
                    for (int i = 0; i < 6; i++) {
                        std::string temp;
                        if (!(iss >> temp)) break;
                        if (temp == "moves") {
                            hit_moves = true;
                            break;
                        }
                        fen += temp + " ";
                    }
                    fen_ok = board.set_fen(fen);
                    if (!hit_moves) iss >> token; // "moves"
                }
                
                if (fen_ok) {
                    while (iss >> token) {
                        Move m = parse_move(board, token);
                        if (m.is_valid()) {
                            board.make_move(m);
                        } else {
                            break;
                        }
                    }
                }
            } else if (token == "eval") {
                if (search_thread.joinable()) { Search::time_over = true; search_thread.join(); }
                std::cout << "info string Eval: " << Eval::evaluate(board) << std::endl;
            } else if (token == "moves") {
                if (search_thread.joinable()) { Search::time_over = true; search_thread.join(); }
                MoveList list;
                MoveGen::generate_pseudo_legal(board, list, false);
                for (int i = 0; i < list.count; i++) {
                    Move m = list.moves[i];
                    board.make_move(m);
                    if (!board.is_in_check((board.side_to_move == WHITE) ? BLACK : WHITE)) {
                        std::cout << move_to_uci(m) << " ";
                    }
                    board.unmake_move(m);
                }
                std::cout << std::endl;
            } else if (token == "go") {
                int depth = 64;
                int64_t time = 0;
                int64_t wtime = 0, btime = 0, winc = 0, binc = 0, movestogo = 0;
                bool has_movetime = false;
                bool has_wtime = false, has_btime = false, has_nodes = false;
                long long nodes_limit = 0;
                int mate_moves = 0;
                bool saw_infinite = false;
                bool has_ponder = false;
                bool saw_limit = false;   // co doc duoc MOT gioi han hop le nao chua
                auto rd_i = [&](int& out) {
                    if (iss >> out) { saw_limit = true; return; }
                    iss.clear();
                    std::string junk; iss >> junk;   // bo token rac de khong lap
                };
                auto rd_i64 = [&](int64_t& out) {
                    if (iss >> out) { saw_limit = true; return; }
                    iss.clear();
                    std::string junk; iss >> junk;
                };
                auto rd_ll = [&](long long& out) {
                    if (iss >> out) { saw_limit = true; return; }
                    iss.clear();
                    std::string junk; iss >> junk;
                };
                while (iss >> token) {
                    if (token == "depth") rd_i(depth);
                    else if (token == "wtime") { rd_i64(wtime); has_wtime = true; }
                    else if (token == "btime") { rd_i64(btime); has_btime = true; }
                    else if (token == "winc") rd_i64(winc);
                    else if (token == "binc") rd_i64(binc);
                    else if (token == "movestogo") rd_i64(movestogo);
                    else if (token == "movetime") { rd_i64(time); has_movetime = true; }
                    else if (token == "infinite") { depth = 64; saw_infinite = true; saw_limit = true; }
                    else if (token == "ponder") { has_ponder = true; depth = 64; saw_limit = true; }
                    else if (token == "nodes") { rd_ll(nodes_limit); has_nodes = true; }
                    else if (token == "mate") rd_i(mate_moves);
                }
                if (!saw_limit && !saw_infinite) depth = 8;
                if (mate_moves > 0) depth = std::min(depth, std::clamp(mate_moves * 2, 1, 64));
                if (depth <= 0) depth = 8;
                if (has_nodes && nodes_limit <= 0) nodes_limit = 1;
                int64_t soft_time = time;
                if (has_movetime) {
                    time = std::max<int64_t>(1, time - move_overhead);
                    soft_time = time;
                } else if (!saw_infinite) {
                    bool has_clock = (board.side_to_move == WHITE) ? has_wtime : has_btime;
                    int64_t my_time = (board.side_to_move == WHITE) ? wtime : btime;
                    int64_t my_inc  = (board.side_to_move == WHITE) ? winc  : binc;
                    bool has_opp_clock = (board.side_to_move == WHITE) ? has_btime : has_wtime;
                    int64_t opp_time = (board.side_to_move == WHITE) ? btime : wtime;
                    if (has_clock) {
                        if (my_time <= 0) {
                            time = 1;
                            soft_time = 1;
                        } else {
                            int ply = std::max(0, 2 * (board.full_moves - 1)) + (board.side_to_move == BLACK ? 1 : 0);
                            const int64_t scaled_time = std::max<int64_t>(1, my_time);
                            int mtg = (movestogo > 0) ? static_cast<int>(std::min<int64_t>(movestogo, 50)) : 50;
                            if (scaled_time < 1000 && movestogo == 0) {
                                mtg = std::max(1, static_cast<int>(scaled_time * 0.05));
                            }
                            int64_t overhead_reserve = std::min<int64_t>(
                                my_time / 4, static_cast<int64_t>(move_overhead) * (2 + mtg));
                            int64_t time_left = std::max<int64_t>(
                                1, my_time + my_inc * (mtg - 1) - overhead_reserve);

                            double opt_scale = 0.0;
                            double max_scale = 0.0;
                            if (movestogo == 0) {
                                if (original_time_adjust < 0.0) {
                                    original_time_adjust = std::clamp(
                                        0.3272 * std::log10(static_cast<double>(time_left)) - 0.4141, 0.75, 1.25);
                                }
                                double log_time_in_sec = std::log10(static_cast<double>(scaled_time) / 1000.0);
                                double opt_constant = std::min(0.0029869 + 0.00033554 * log_time_in_sec, 0.004905);
                                double max_constant = std::max(3.3744 + 3.0608 * log_time_in_sec, 3.1441);

                                opt_scale = std::min(0.012112 + std::pow(ply + 3.22713, 0.46866) * opt_constant,
                                                     0.19404 * static_cast<double>(my_time) / static_cast<double>(time_left))
                                          * original_time_adjust;
                                max_scale = std::min(6.873, max_constant + ply / 12.352);
                            } else {
                                opt_scale = std::min((0.88 + ply / 116.4) / mtg,
                                                     0.88 * static_cast<double>(my_time) / static_cast<double>(time_left));
                                max_scale = 1.3 + 0.11 * mtg;
                            }

                            if (has_opp_clock && movestogo != 1) {
                                double time_advantage = static_cast<double>(my_time - opp_time)
                                                      / (1.0 + static_cast<double>(my_time) + static_cast<double>(opp_time));
                                opt_scale *= 1.0 + 0.9 * std::min(time_advantage, 0.0);
                            }

                            soft_time = static_cast<int64_t>(std::max(1.0, opt_scale * static_cast<double>(time_left)));
                            if (has_ponder) {
                                soft_time += soft_time / 4;
                            }
                            int64_t hard_cap = static_cast<int64_t>(
                                std::max(1.0, 0.80 * static_cast<double>(my_time) - static_cast<double>(move_overhead)));
                            time = static_cast<int64_t>(std::clamp(
                                std::min(static_cast<double>(hard_cap), max_scale * static_cast<double>(soft_time)),
                                1.0, static_cast<double>(hard_cap)));
                            soft_time = std::min(soft_time, time);
                        }
                    } else if (has_wtime || has_btime) {
                        depth = 8;
                    }
                }
                int hard_ms = static_cast<int>(std::clamp<int64_t>(time, 0, 2000000000LL));
                int soft_ms = static_cast<int>(std::clamp<int64_t>(soft_time, 0, 2000000000LL));
                if (search_thread.joinable()) {
                    Search::time_over = true;
                    search_thread.join();
                }
                Search::time_over = false;
                Search::is_pondering.store(has_ponder, std::memory_order_release);
                search_thread = std::thread(Search::start_search, std::cref(board), depth, hard_ms, soft_ms,
                                            num_threads, nodes_limit, saw_infinite);
            } else if (token == "ponderhit") {
                Search::ponderhit();
            } else if (token == "stop") {
                Search::time_over = true;
                Search::is_pondering.store(false, std::memory_order_release);
                if (search_thread.joinable()) {
                    search_thread.join();
                }
            } else if (token == "perft") {
                if (search_thread.joinable()) { Search::time_over = true; search_thread.join(); }
                int depth = 5;
                if (iss >> token) {
                    try {
                        depth = std::clamp(std::stoi(token), 0, 20);
                    } catch (const std::exception&) {
                        depth = 5;
                    }
                }
                auto start = std::chrono::steady_clock::now();
                uint64_t nodes = Search::perft(board, depth);
                auto end = std::chrono::steady_clock::now();
                std::chrono::duration<double> elapsed = end - start;
                std::cout << "Depth " << depth << ": " << nodes << " nodes, "
                          << elapsed.count() << " seconds\n";
            } else if (token == "bench") {
                if (search_thread.joinable()) { Search::time_over = true; search_thread.join(); }
                int bench_depth = 12;
                bool cold = false;
                bool depth_set = false;
                while (iss >> token) {
                    if (token == "cold") {
                        cold = true;
                    } else {
                        try {
                            bench_depth = std::clamp(std::stoi(token), 1, 32);
                            depth_set = true;
                        } catch (const std::exception&) { }
                    }
                }
                if (cold && !depth_set) bench_depth = 7;
                run_bench(bench_depth, cold);
            } else if (token == "d") {
                if (search_thread.joinable()) { Search::time_over = true; search_thread.join(); }
                board.print();
            } else if (token == "quit") {
                Search::time_over = true;
                if (search_thread.joinable()) {
                    search_thread.join();
                }
                break;
            }
        }
        Search::time_over = true;
        if (search_thread.joinable()) {
            search_thread.join();
        }
        Search::shutdown();
    }
}
