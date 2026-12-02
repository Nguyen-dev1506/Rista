import http.server
import socketserver
import json
import threading
import time
import os
import sys
from datetime import datetime
import chess
import chess.engine
import chess.pgn

PORT = 5050
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

class MatchManager:
    def __init__(self):
        self.board = chess.Board()
        self.is_running = False
        self.white_name = "Rista 3.7"
        self.black_name = "Fruit 2.1"
        self.base_time_sec = 180.0
        self.increment_sec = 0.0
        self.white_time_left = 180.0
        self.black_time_left = 180.0
        self.turn_start_time = None
        self.stockfish_eval = 0.0 # Pawns from White's POV
        self.last_move = ""
        self.last_badge = None
        self.moves_history = []
        self.moves_eval = []
        self.game_over = False
        self.result_text = "*"
        self.engine_white = None
        self.engine_black = None
        self.evaluator = None
        self.thread = None
        self.eval_thread = None
        self.lock = threading.Lock()
        self.game_pgn = chess.pgn.Game()
        self.tournament_active = False
        self.tournament_total_games = 10
        self.tournament_game_num = 0
        self.tournament_rista_pts = 0.0
        self.tournament_fruit_pts = 0.0
        self.tournament_wins = 0
        self.tournament_draws = 0
        self.tournament_losses = 0
        self.tournament_summary = None
        self.tournament_thread = None
        self._init_evaluator()

    def _init_evaluator(self):
        sf_path = os.path.join(ROOT_DIR, "stockfish.exe")
        if os.path.isfile(sf_path):
            try:
                self.evaluator = chess.engine.SimpleEngine.popen_uci(sf_path)
                self.evaluator.configure({"Threads": 1, "Hash": 16})
                print("Stockfish 16.1 Live Evaluator connected!")
            except Exception as e:
                print(f"Error starting Stockfish evaluator: {e}")
                self.evaluator = None

    def get_pgn_text(self):
        self.game_pgn.headers["Event"] = "Rista vs Fruit Challenge"
        self.game_pgn.headers["Site"] = "Localhost GUI"
        self.game_pgn.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
        self.game_pgn.headers["White"] = self.white_name
        self.game_pgn.headers["Black"] = self.black_name
        self.game_pgn.headers["Result"] = self.result_text.split(" ")[0] if self.result_text != "*" else "*"
        self.game_pgn.headers["TimeControl"] = f"{int(self.base_time_sec)}+{int(self.increment_sec)}"

        game = chess.pgn.Game()
        for k, v in self.game_pgn.headers.items():
            game.headers[k] = v
        node = game
        tmp_board = chess.Board()
        for san in self.moves_history:
            try:
                move = tmp_board.parse_san(san)
                node = node.add_variation(move)
                tmp_board.push(move)
            except Exception:
                break
        return str(game)

    def get_state(self):
        with self.lock:
            w_time = self.white_time_left
            b_time = self.black_time_left
            if self.is_running and self.turn_start_time:
                elapsed = time.time() - self.turn_start_time
                if self.board.turn == chess.WHITE:
                    w_time = max(0.0, w_time - elapsed)
                else:
                    b_time = max(0.0, b_time - elapsed)

            return {
                "fen": self.board.fen(),
                "turn": "white" if self.board.turn == chess.WHITE else "black",
                "is_running": self.is_running,
                "game_over": self.game_over,
                "result": self.result_text,
                "eval": round(self.stockfish_eval, 2), # Live neutral evaluation from Stockfish
                "last_move": self.last_move,
                "last_badge": self.last_badge,
                "moves": self.moves_history,
                "moves_eval": self.moves_eval,
                "white": self.white_name,
                "black": self.black_name,
                "white_time": round(w_time, 1),
                "black_time": round(b_time, 1),
                "base_time": self.base_time_sec,
                "increment": self.increment_sec,
                "pgn": self.get_pgn_text(),
                "tournament": {
                    "active": self.tournament_active,
                    "game": self.tournament_game_num,
                    "total": self.tournament_total_games,
                    "rista_pts": round(self.tournament_rista_pts, 1),
                    "fruit_pts": round(self.tournament_fruit_pts, 1),
                    "wins": self.tournament_wins,
                    "draws": self.tournament_draws,
                    "losses": self.tournament_losses,
                    "summary": self.tournament_summary
                }
            }

    def stop(self):
        self.tournament_active = False
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self._cleanup_game_engines()

    def _cleanup_game_engines(self):
        try:
            if self.engine_white:
                self.engine_white.quit()
        except Exception:
            pass
        try:
            if self.engine_black:
                self.engine_black.quit()
        except Exception:
            pass
        self.engine_white = None
        self.engine_black = None

    def _start_single_game(self, white_engine_type="rista_unified", black_engine_type="fruit", base_time_min=3.0, inc_sec=0.0, threads=6):
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self._cleanup_game_engines()

        self.board = chess.Board()
        self.moves_history = []
        self.moves_eval = []
        self.last_move = ""
        self.last_badge = None
        self.stockfish_eval = 0.0
        self.game_over = False
        self.result_text = "*"
        self.base_time_sec = float(base_time_min) * 60.0
        self.increment_sec = float(inc_sec)
        self.white_time_left = self.base_time_sec
        self.black_time_left = self.base_time_sec
        self.turn_start_time = None

        engine_defs = {
            "rista_39": {
                "name": "Rista 3.9 (~3525 Elo)",
                "path": os.path.join(ROOT_DIR, "release", "rista-3.9-win-x64-avx2.exe")
            },
            "carp_301": {
                "name": "Carp 3.0.1 (~3525 Elo)",
                "path": os.path.join(ROOT_DIR, "tools", "carp-3.0.1-v3.exe")
            },
            "bitfox_300": {
                "name": "Bitfox 3.0.0 (~3500 Elo)",
                "path": os.path.join(ROOT_DIR, "tools", "bitfox3", "bitfox-3.0.0-windows-x86_64", "bitfox-avx2.exe")
            },
            "berserk_6": {
                "name": "Berserk 6 (~3440 Elo)",
                "path": os.path.join(ROOT_DIR, "tools", "berserk-6-x64-avx2.exe")
            },
            "weiss_20": {
                "name": "Weiss 2.0 (~3240 Elo)",
                "path": os.path.join(ROOT_DIR, "tools", "weiss2", "weiss-pext.exe")
            },
            "laser_17": {
                "name": "Laser 1.7 (~3160 Elo)",
                "path": os.path.join(ROOT_DIR, "tools", "Laser-1_7-BMI2.exe")
            },
            "gull_3": {
                "name": "Gull 3 (~3100 Elo)",
                "path": r"D:\Program apps of By\Gull3\Gull 3\Gull 3 x64 BMI2.exe"
            },
            "stockfish_10": {
                "name": "Stockfish 1.0 (~2900 Elo)",
                "path": os.path.join(ROOT_DIR, "tools", "stockfish-1.0.exe")
            },
            "rista_38_old": {
                "name": "Rista 3.8 HCE (~2890 Elo)",
                "path": r"d:\Program apps of By\Backups\Rista_3.8_TinhHoa_Backup_2026-11-25\rista_3.8.exe"
            },
            "rista_32": {
                "name": "Rista 3.2 (~2800 Elo)",
                "path": r"D:\Program apps of By\Projects\Games_and_Engines\chess engine backup 3.2\rista.exe"
            },
            "fruit": {
                "name": "Fruit 2.1 (~2780 Elo)",
                "path": os.path.join(ROOT_DIR, "fruit.exe")
            }
        }

        w_def = engine_defs.get(white_engine_type, engine_defs["rista_39"])
        b_def = engine_defs.get(black_engine_type, engine_defs["fruit"])

        self.white_name = w_def["name"]
        self.black_name = b_def["name"]

        try:
            self.engine_white = chess.engine.SimpleEngine.popen_uci(w_def["path"], cwd=ROOT_DIR)
            self.engine_black = chess.engine.SimpleEngine.popen_uci(b_def["path"], cwd=ROOT_DIR)
            self.engine_white.configure({"Hash": 32})
            self.engine_black.configure({"Hash": 32})
            
            # Configure multi-threading if engine supports Threads option
            if "Threads" in self.engine_white.options and threads > 0:
                try:
                    self.engine_white.configure({"Threads": int(threads)})
                except Exception:
                    pass
            if "Threads" in self.engine_black.options and threads > 0:
                try:
                    self.engine_black.configure({"Threads": int(threads)})
                except Exception:
                    pass
        except Exception as e:
            print(f"Error opening engines: {e}")
            self.result_text = f"Error: {e}"
            self.game_over = True
            return False

        self.is_running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        return True

    def start(self, white_engine_type="rista_unified", black_engine_type="fruit", base_time_min=3.0, inc_sec=0.0, threads=6):
        self.stop()
        return self._start_single_game(white_engine_type, black_engine_type, base_time_min, inc_sec, threads)

    def start_tournament(self, total_games=10, time_min=1.0, inc_sec=1.0, threads=4):
        self.stop()
        self.tournament_active = True
        self.tournament_total_games = int(total_games)
        self.tournament_game_num = 0
        self.tournament_rista_pts = 0.0
        self.tournament_fruit_pts = 0.0
        self.tournament_wins = 0
        self.tournament_draws = 0
        self.tournament_losses = 0
        self.tournament_summary = None

        pgn_file = os.path.join(ROOT_DIR, "giai_dau_10_van.pgn")
        if os.path.exists(pgn_file):
            try: os.remove(pgn_file)
            except: pass

        self.tournament_thread = threading.Thread(
            target=self._run_tournament_loop,
            args=(self.tournament_total_games, float(time_min), float(inc_sec), int(threads)),
            daemon=True
        )
        self.tournament_thread.start()
        return True

    def _run_tournament_loop(self, total_games, time_min, inc_sec, threads):
        print(f"\n=======================================================")
        print(f"   BẮT ĐẦU GIẢI ĐẤU TỰ ĐỘNG {total_games} VÁN ({time_min}m+{inc_sec}s BLITZ)")
        print(f"=======================================================")
        pgn_file = os.path.join(ROOT_DIR, "giai_dau_10_van.pgn")

        for g in range(1, total_games + 1):
            if not self.tournament_active:
                break
            self.tournament_game_num = g
            rista_is_white = (g % 2 == 1)
            w_engine = "rista_unified" if rista_is_white else "fruit"
            b_engine = "fruit" if rista_is_white else "rista_unified"

            w_label = "Rista (Trắng)" if rista_is_white else "Fruit (Trắng)"
            b_label = "Fruit (Đen)" if rista_is_white else "Rista (Đen)"
            print(f"\n[Ván {g:02d}/{total_games}] {w_label} vs {b_label} đang thi đấu...", flush=True)

            self._start_single_game(w_engine, b_engine, time_min, inc_sec, threads)

            while self.is_running and self.tournament_active:
                time.sleep(0.3)

            if not self.tournament_active:
                break

            with self.lock:
                outcome = self.board.outcome(claim_draw=True)
                if outcome:
                    if outcome.winner == chess.WHITE:
                        r_pts = 1.0 if rista_is_white else 0.0
                    elif outcome.winner == chess.BLACK:
                        r_pts = 0.0 if rista_is_white else 1.0
                    else:
                        r_pts = 0.5
                else:
                    r_pts = 0.5

                self.tournament_rista_pts += r_pts
                self.tournament_fruit_pts += (1.0 - r_pts)
                if r_pts == 1.0:
                    self.tournament_wins += 1
                    verdict = "Rista THẮNG (+1)"
                elif r_pts == 0.0:
                    self.tournament_losses += 1
                    verdict = "Fruit THẮNG (0)"
                else:
                    self.tournament_draws += 1
                    verdict = "HÒA (=)"

                try:
                    with open(pgn_file, "a", encoding="utf-8") as f:
                        f.write(self.get_pgn_text() + "\n\n")
                except Exception:
                    pass

            print(f"-> Ván {g} kết thúc: {verdict}! Tỉ số hiện tại: Rista {self.tournament_rista_pts} - Fruit {self.tournament_fruit_pts}", flush=True)
            time.sleep(2.5)

        if self.tournament_active:
            import math
            total = self.tournament_total_games
            wins = self.tournament_wins
            draws = self.tournament_draws
            losses = self.tournament_losses
            score = self.tournament_rista_pts / total
            clamped = max(0.01, min(0.99, score))
            delta = -400.0 * math.log10(1.0 / clamped - 1.0)
            p_w = wins / total
            p_d = draws / total
            p_l = losses / total
            var_s = (p_w * (1 - score)**2 + p_d * (0.5 - score)**2 + p_l * (0 - score)**2) / total
            se = math.sqrt(max(0.0, var_s))
            margin = 1.96 * (400.0 / (math.log(10) * clamped * (1.0 - clamped))) * se if se > 0 else 60.0
            est_elo = 2830 + delta

            summary = f"Rista: {self.tournament_rista_pts:.1f}/{total} (+{wins} ={draws} -{losses}) | Elo ước tính: {est_elo:.0f} (±{margin:.0f}) so với Fruit (2830)"
            self.tournament_summary = summary
            self.tournament_active = False
            print(f"\n=======================================================")
            print(f"   HOÀN TẤT GIẢI ĐẤU {total} VÁN!")
            print(f"   {summary}")
            print(f"=======================================================\n", flush=True)

    def _async_eval_position(self, fen):
        if not self.evaluator:
            return
        try:
            b = chess.Board(fen)
            # Fast analysis purely for GUI bar (does NOT suggest moves to players)
            info = self.evaluator.analyse(b, chess.engine.Limit(time=0.08, depth=12))
            if "score" in info:
                s = info["score"].white()
                if s.is_mate():
                    self.stockfish_eval = 15.0 if s.mate() > 0 else -15.0
                else:
                    cp = s.score()
                    if cp is not None:
                        self.stockfish_eval = cp / 100.0
        except Exception:
            pass

    def _classify_move(self, board_before, move):
        dest_sq = chess.square_name(move.to_square)
        if not self.evaluator:
            return {"type": "normal", "symbol": "", "label": "", "square": dest_sq, "loss": 0.0}

        mover_color = board_before.turn
        try:
            info_before = self.evaluator.analyse(board_before, chess.engine.Limit(time=0.04, depth=10))
            best_move = info_before.get("pv", [None])[0]
            score_before = info_before.get("score")

            board_after = board_before.copy()
            board_after.push(move)
            info_after = self.evaluator.analyse(board_after, chess.engine.Limit(time=0.04, depth=10))
            score_after = info_after.get("score")

            def to_score(s, color):
                if not s:
                    return 0.0
                sc = s.pov(color)
                if sc.is_mate():
                    return 25.0 if sc.mate() > 0 else -25.0
                return (sc.score() or 0) / 100.0

            sb = to_score(score_before, mover_color)
            sa = to_score(score_after, mover_color)
            loss = max(0.0, sb - sa)

            # Update live neutral eval from White's POV
            self.stockfish_eval = sa if mover_color == chess.WHITE else -sa

            # Detect Piece Sacrifice (Brilliant !!)
            moved_piece = board_before.piece_at(move.from_square)
            is_sac = False
            if moved_piece and moved_piece.piece_type in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]:
                opp_color = not mover_color
                if board_after.is_attacked_by(opp_color, move.to_square):
                    victim = board_before.piece_at(move.to_square)
                    piece_vals = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
                    victim_val = piece_vals.get(victim.piece_type, 1) if victim else 0
                    if victim_val < piece_vals.get(moved_piece.piece_type, 3):
                        is_sac = True

            if is_sac and sa >= 0.5 and loss <= 0.25:
                return {"type": "brilliant", "symbol": "💎", "label": "Thiên tài !!", "square": dest_sq, "loss": round(loss, 2)}

            if len(self.moves_history) < 10 and (move == best_move or loss <= 0.06):
                return {"type": "book", "symbol": "📖", "label": "Sách khai cuộc", "square": dest_sq, "loss": round(loss, 2)}

            if move == best_move or loss <= 0.08:
                return {"type": "best", "symbol": "★", "label": "Nước đi tốt nhất", "square": dest_sq, "loss": round(loss, 2)}
            elif loss <= 0.30:
                return {"type": "excellent", "symbol": "✓", "label": "Xuất sắc", "square": dest_sq, "loss": round(loss, 2)}
            elif loss <= 0.65:
                return {"type": "good", "symbol": "👍", "label": "Tốt", "square": dest_sq, "loss": round(loss, 2)}
            elif loss <= 1.30:
                return {"type": "inaccuracy", "symbol": "?!", "label": "Không chính xác", "square": dest_sq, "loss": round(loss, 2)}
            elif loss <= 2.50:
                return {"type": "mistake", "symbol": "?", "label": "Sai lầm", "square": dest_sq, "loss": round(loss, 2)}
            else:
                return {"type": "blunder", "symbol": "??", "label": "Sai lầm nghiêm trọng", "square": dest_sq, "loss": round(loss, 2)}
        except Exception:
            return {"type": "normal", "symbol": "", "label": "", "square": dest_sq, "loss": 0.0}

    def _run_loop(self):
        while self.is_running and not self.board.is_game_over(claim_draw=True):
            is_white = (self.board.turn == chess.WHITE)
            current_engine = self.engine_white if is_white else self.engine_black
            
            if (is_white and self.white_time_left <= 0) or (not is_white and self.black_time_left <= 0):
                self.result_text = "0-1 (Trắng hết giờ!)" if is_white else "1-0 (Đen hết giờ!)"
                break

            self.turn_start_time = time.time()

            try:
                board_before = self.board.copy()
                limit = chess.engine.Limit(
                    white_clock=self.white_time_left,
                    black_clock=self.black_time_left,
                    white_inc=self.increment_sec,
                    black_inc=self.increment_sec
                )
                result = current_engine.play(self.board, limit)
                
                if not self.is_running:
                    break

                elapsed = time.time() - self.turn_start_time

                if is_white:
                    self.white_time_left = max(0.0, self.white_time_left - elapsed + self.increment_sec)
                else:
                    self.black_time_left = max(0.0, self.black_time_left - elapsed + self.increment_sec)

                move = result.move
                san_move = self.board.san(move)
                badge = self._classify_move(board_before, move)
                
                with self.lock:
                    self.board.push(move)
                    self.last_move = move.uci()
                    self.last_badge = badge
                    self.moves_history.append(san_move)
                    self.moves_eval.append(badge)

            except Exception as e:
                print(f"Error during match: {e}")
                break

        with self.lock:
            self.is_running = False
            self.game_over = True
            if self.result_text == "*":
                outcome = self.board.outcome(claim_draw=True)
                if outcome:
                    if outcome.winner == chess.WHITE:
                        self.result_text = f"1-0 ({self.white_name} thắng!)"
                    elif outcome.winner == chess.BLACK:
                        self.result_text = f"0-1 ({self.black_name} thắng!)"
                    else:
                        self.result_text = "1/2-1/2 (Hòa cờ)"
                else:
                    self.result_text = "Trận đấu dừng"

        self._cleanup_game_engines()

manager = MatchManager()

class ChessRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def do_GET(self):
        if self.path == "/api/state":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            state = manager.get_state()
            self.wfile.write(json.dumps(state).encode("utf-8"))
        else:
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/start":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body) if body else {}
            w = data.get("white", "rista_unified")
            b = data.get("black", "fruit")
            t = float(data.get("time_min", 3.0))
            inc = float(data.get("inc_sec", 0.0))
            th = int(data.get("threads", 6))
            success = manager.start(w, b, t, inc, th)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": success}).encode("utf-8"))
        elif self.path == "/api/start_tournament":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body) if body else {}
            total = int(data.get("games", 10))
            t = float(data.get("time_min", 1.0))
            inc = float(data.get("inc_sec", 1.0))
            th = int(data.get("threads", 4))
            success = manager.start_tournament(total, t, inc, th)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": success}).encode("utf-8"))
        elif self.path == "/api/stop":
            manager.stop()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

def main():
    os.chdir(BASE_DIR)
    with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), ChessRequestHandler) as httpd:
        print(f"Rista GUI Server running at http://127.0.0.1:{PORT}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server...")
            manager.stop()
            if manager.evaluator:
                manager.evaluator.quit()
            httpd.server_close()

if __name__ == "__main__":
    main()
