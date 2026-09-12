#include "uci.h"
#include <algorithm>
#include "board.h"
#include "search.h"
#include "movegen.h"
#include "tt.h"
#include <iostream>
#include <string>
#include <sstream>
#include <thread>
#include <filesystem>
#include "book.h"
#include "eval.h"
extern "C" {
#include "fathom/tbprobe.h"
}

namespace UCI {
    Move parse_move(Board& board, const std::string& move_str) {
        MoveList list;
        MoveGen::generate_pseudo_legal(board, list, false);
        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            char pv_str[6];
            pv_str[0] = 'a' + (m.from() % 8);
            pv_str[1] = '1' + (m.from() / 8);
            pv_str[2] = 'a' + (m.to() % 8);
            pv_str[3] = '1' + (m.to() / 8);
            pv_str[4] = '\0';
            if (m.flags() >= N_PROMO) {
                if (m.flags() == Q_PROMO || m.flags() == Q_PROMO_CAP) pv_str[4] = 'q';
                if (m.flags() == R_PROMO || m.flags() == R_PROMO_CAP) pv_str[4] = 'r';
                if (m.flags() == B_PROMO || m.flags() == B_PROMO_CAP) pv_str[4] = 'b';
                if (m.flags() == N_PROMO || m.flags() == N_PROMO_CAP) pv_str[4] = 'n';
                pv_str[5] = '\0';
            }
            if (move_str == std::string(pv_str)) {
                return m;
            }
        }
        return Move();
    }

    void loop(const char* exe_path) {
        Search::init_LMR();
        tb_init("syzygy");
        std::cout << "info string Syzygy tablebases default loaded, largest: " << TB_LARGEST << std::endl;
        std::filesystem::path exe_dir = std::filesystem::absolute(exe_path).parent_path();
        
        std::filesystem::path nnue_path = exe_dir / "nets" / "rista_compact_latest_2.nnue";
        // NOTE: NNUE inference bugs are fixed (see nnue.cpp), but the current
        // 40-epoch net itself is still under-trained (weak piece-safety/
        // positional judgement). Falling back to HCE (eval.cpp) until a
        // better-trained net is available -- re-enable once that net is ready.
        // NNUE::init(nnue_path.string());
        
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
            std::istringstream iss(line);
            std::string token;
            iss >> token;
            
            if (token == "uci") {
                std::cout << "id name Rista 3.7" << std::endl;
                std::cout << "id author Nguyen-dev1506" << std::endl;
                std::cout << "option name Hash type spin default 16 min 1 max 1024\n";
                std::cout << "option name Threads type spin default 1 min 1 max 128\n";
                std::cout << "option name Move Overhead type spin default 30 min 0 max 1000" << std::endl;
                std::cout << "option name OwnBook type check default true" << std::endl;
                std::cout << "option name NonPVCheckExt type check default true" << std::endl;
                std::cout << "option name ImprovingBonus type check default true" << std::endl;
                std::cout << "option name SingularExt type check default true" << std::endl;
                std::cout << "option name EvalFile type string default nets/rista_compact_latest_2.nnue" << std::endl;
                std::cout << "option name SyzygyPath type string default <empty>" << std::endl;
                std::cout << "uciok" << std::endl;
            } else if (token == "isready") {
                std::cout << "readyok" << std::endl;
            } else if (token == "setoption") {
                std::string name, value;
                iss >> token; // name
                iss >> name;
                iss >> token; // value
                iss >> std::ws;
                std::getline(iss, value);
                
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
                } else if (name == "EvalFile") {
                    if (!value.empty()) {
                        // NNUE::init(value); // temporarily disabled, see loop() note above
                    }
                } else if (name == "SyzygyPath") {
                    tb_init(value.c_str());
                    if (TB_LARGEST > 0) {
                        std::cout << "info string Syzygy tablebases loaded, largest: " << TB_LARGEST << "\n";
                    } else {
                        std::cout << "info string Syzygy tablebases not found or invalid\n";
                    }
                }
            } else if (token == "ucinewgame") {
                if (search_thread.joinable()) {
                    Search::time_over = true;
                    search_thread.join();
                }
                TT.clear();
                Search::clear_history();
            } else if (token == "isready") {
                if (NNUE::is_loaded() == false) {
                    // NNUE::init("nets/rista_compact_latest_2.nnue"); // temporarily disabled, see loop() note above
                }
                std::cout << "readyok" << std::endl;
            } else if (token == "position") {
                if (search_thread.joinable()) {
                    Search::time_over = true;
                    search_thread.join();
                }
                std::string pos_type;
                iss >> pos_type;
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
                    board.set_fen(fen);
                    if (!hit_moves) iss >> token; // "moves"
                }
                
                while (iss >> token) {
                    Move m = parse_move(board, token);
                    if (m.is_valid()) {
                        board.make_move(m);
                    }
                }
            } else if (token == "eval") {
                std::cout << "info string Eval: " << Eval::evaluate(board) << std::endl;
            } else if (token == "moves") {
                MoveList list;
                MoveGen::generate_pseudo_legal(board, list, false);
                for (int i = 0; i < list.count; i++) {
                    Move m = list.moves[i];
                    board.make_move(m);
                    if (!board.is_in_check((board.side_to_move == WHITE) ? BLACK : WHITE)) {
                        std::cout << (char)('a' + (m.from() % 8)) << (char)('1' + (m.from() / 8));
                        std::cout << (char)('a' + (m.to() % 8)) << (char)('1' + (m.to() / 8)) << " ";
                    }
                    board.unmake_move(m);
                }
                std::cout << std::endl;
            } else if (token == "go") {
                int depth = 64;
                int time = 0;
                int wtime = 0, btime = 0, winc = 0, binc = 0, movestogo = 0;
                bool has_movetime = false;
                long long nodes_limit = 0;
                int mate_moves = 0;
                bool saw_infinite = false;
                bool saw_limit = false;   // co doc duoc MOT gioi han hop le nao chua
                // FIX: `iss >> x` that bai (thieu so, hoac chu thay vi so) lam
                // stream vao trang thai fail, nen MOI token sau do bi bo qua --
                // "go depth movetime 1000" mat luon movetime. Va gia tri con lai
                // (depth 64 / time 0) chinh la "khong gioi han", nen bat ky `go`
                // hong nao cung thanh search VO HAN: engine im lang mai mai,
                // trong y het treo. Do duoc: `go depth`, `go`, `go movetime`,
                // `go wtime` -- ca 4 deu khong bao gio tra bestmove.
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
                    else if (token == "wtime") rd_i(wtime);
                    else if (token == "btime") rd_i(btime);
                    else if (token == "winc") rd_i(winc);
                    else if (token == "binc") rd_i(binc);
                    else if (token == "movestogo") rd_i(movestogo);
                    else if (token == "movetime") { rd_i(time); has_movetime = true; }
                    else if (token == "infinite") { depth = 64; saw_infinite = true; saw_limit = true; }
                    else if (token == "ponder") { /* not implemented */ }
                    else if (token == "nodes") rd_ll(nodes_limit);
                    else if (token == "mate") rd_i(mate_moves);
                }
                // San an toan: neu khong doc duoc gioi han nao va cung khong phai
                // `go infinite`, dung depth 8 thay vi search vo han. Mot GUI gui
                // `go` hong van luon nhan duoc bestmove.
                if (!saw_limit && !saw_infinite) depth = 8;
                if (depth <= 0) depth = 8;
                if (!has_movetime) {
                    int my_time = (board.side_to_move == WHITE) ? wtime : btime;
                    int my_inc  = (board.side_to_move == WHITE) ? winc  : binc;
                    if (my_time > 0) {
                        int moves_left = (movestogo > 0) ? movestogo : 30;
                        time = my_time / moves_left + (my_inc * 3 / 4);
                        // FIX: buffer 50ms co dinh lam `time` VE 0 khi dong ho
                        // gan can. Va time == 0 nghia la "KHONG GIOI HAN" ->
                        // search vo han -> treo -> thua gio, dung luc te nhat.
                        // Do duoc: `go wtime 50 btime 50` truoc day KHONG BAO
                        // GIO tra bestmove (50/30 = 1, roi min(1, 50-50=0) = 0).
                        // Buffer gio ti le theo dong ho con lai, va time bi kep
                        // san duoi o 1ms.
                        // Du tru an toan TI LE theo dong ho con lai, khong phai
                        // hang so. Voi `movestogo 1` va 30s, cong thuc goc chi
                        // chua 45ms -- qua mong cho giai thuc, noi GUI va tien
                        // trinh cong them do tre. Cong them Move Overhead do
                        // trong tai dat (chuan UCI).
                        int reserve = std::max(50, my_time / 20) + move_overhead;
                        if (my_time <= 200) reserve = my_time / 4 + move_overhead;
                        time = std::min(time, my_time - reserve);
                        if (my_time - 50 >= 50 && time < 50) time = 50;
                        // time == 0 nghia la KHONG GIOI HAN -> search vo han ->
                        // treo -> thua gio. Phai kep san duoi.
                        if (time < 1) time = 1;
                    }
                }
                // Soft limit: only used to decide whether to start another ID
                // iteration, never to abort mid-search. "time" above remains the
                // hard limit exactly as computed/fixed before -- untouched here.
                int soft_time = time;
                if (!has_movetime && time > 0) {
                    soft_time = time * 6 / 10; // ~60% of the hard limit
                }
                if (search_thread.joinable()) {
                    Search::time_over = true;
                    search_thread.join();
                }
                Search::time_over = false;
                // FIX: truyen ca nodes_limit (truoc day parse roi bo di).
                search_thread = std::thread(Search::start_search, board, depth, time, soft_time,
                                            num_threads, nodes_limit);
            } else if (token == "stop") {
                Search::time_over = true;
                if (search_thread.joinable()) {
                    search_thread.join();
                }
            } else if (token == "perft") {
                int depth = 5;
                if (iss >> token) depth = std::stoi(token);
                auto start = std::chrono::steady_clock::now();
                uint64_t nodes = Search::perft(board, depth);
                auto end = std::chrono::steady_clock::now();
                std::chrono::duration<double> elapsed = end - start;
                std::cout << "Depth " << depth << ": " << nodes << " nodes, "
                          << elapsed.count() << " seconds\n";
            } else if (token == "d") {
                board.print();
            } else if (token == "quit") {
                Search::time_over = true;
                if (search_thread.joinable()) {
                    search_thread.join();
                }
                break;
            }
        }
    }
}
