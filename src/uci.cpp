#include "uci.h"
#include <algorithm>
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
                board.make_move(m);
                bool legal = !board.is_in_check((board.side_to_move == WHITE) ? BLACK : WHITE);
                board.unmake_move(m);
                if (legal) return m;
                return Move();
            }
        }
        return Move();
    }

    void loop(const char* exe_path) {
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
        std::string line;
        Board board;
        int num_threads = 1;
        int move_overhead = 30;   // ms tru ra de bu do tre GUI/tien trinh
        std::thread search_thread;
        
        while (std::getline(std::cin, line)) {
            line = trim_str(line);
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string token;
            iss >> token;
            
            if (token == "uci") {
                std::cout << "id name Rista 6.1" << std::endl;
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
                    NNUE::set_enabled(value == "true");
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
                        if (NNUE::init(value) && !was_loaded) {
                            NNUE::set_enabled(true);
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
                int time = 0;
                int wtime = 0, btime = 0, winc = 0, binc = 0, movestogo = 0;
                bool has_movetime = false;
                bool has_wtime = false, has_btime = false, has_nodes = false;
                long long nodes_limit = 0;
                int mate_moves = 0;
                bool saw_infinite = false;
                bool saw_limit = false;   // co doc duoc MOT gioi han hop le nao chua
                auto rd_i = [&](int& out) {
                    if (iss >> out) { saw_limit = true; return; }
                    iss.clear();
                    std::string junk; iss >> junk;   // bo token rac de khong lap
                };
                auto rd_ll = [&](long long& out) {
                    if (iss >> out) { saw_limit = true; return; }
                    iss.clear();
                    std::string junk; iss >> junk;
                };
                while (iss >> token) {
                    if (token == "depth") rd_i(depth);
                    else if (token == "wtime") { rd_i(wtime); has_wtime = true; }
                    else if (token == "btime") { rd_i(btime); has_btime = true; }
                    else if (token == "winc") rd_i(winc);
                    else if (token == "binc") rd_i(binc);
                    else if (token == "movestogo") rd_i(movestogo);
                    else if (token == "movetime") { rd_i(time); has_movetime = true; }
                    else if (token == "infinite") { depth = 64; saw_infinite = true; saw_limit = true; }
                    else if (token == "ponder") { depth = 64; saw_infinite = true; saw_limit = true; }
                    else if (token == "nodes") { rd_ll(nodes_limit); has_nodes = true; }
                    else if (token == "mate") rd_i(mate_moves);
                }
                if (!saw_limit && !saw_infinite) depth = 8;
                if (mate_moves > 0) depth = std::min(depth, std::clamp(mate_moves * 2, 1, 64));
                if (depth <= 0) depth = 8;
                if (has_nodes && nodes_limit <= 0) nodes_limit = 1;
                int soft_time = time;
                if (has_movetime) {
                    if (time <= 0) time = 1;
                    soft_time = time;
                } else if (!saw_infinite) {
                    bool has_clock = (board.side_to_move == WHITE) ? has_wtime : has_btime;
                    int my_time = (board.side_to_move == WHITE) ? wtime : btime;
                    int my_inc  = (board.side_to_move == WHITE) ? winc  : binc;
                    if (has_clock) {
                        if (my_time <= 0) {
                            time = 1;
                            soft_time = 1;
                        } else {
                            int moves_left = (movestogo > 0) ? movestogo : 28;
                            int base_time = my_time / moves_left + (my_inc * 7 / 10);
                            int reserve = std::min(my_time / 4, std::max(20, my_time / 10)) + move_overhead;
                            int available = std::max(1, my_time - reserve);
                            int soft_cap = (movestogo > 0 && movestogo <= 2) ? available : std::max(1, available / 2);
                            soft_time = std::clamp(base_time, 1, soft_cap);
                            time = std::clamp(base_time * 3, 1, available);
                        }
                    } else if (has_wtime || has_btime) {
                        depth = 8;
                    }
                }
                if (search_thread.joinable()) {
                    Search::time_over = true;
                    search_thread.join();
                }
                Search::time_over = false;
                search_thread = std::thread(Search::start_search, std::cref(board), depth, time, soft_time,
                                            num_threads, nodes_limit, saw_infinite);
            } else if (token == "stop") {
                Search::time_over = true;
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
