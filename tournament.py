# -*- coding: utf-8 -*-
"""
GIAI DAU NOI BO RISTA - ROUND ROBIN TOURNAMENT
Moi ban dau voi moi ban, xep hang theo diem.
"""
import chess
import chess.engine
import sys
import os
from datetime import datetime

# Fix encoding cho Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = r"D:\Program apps of By\Rista_beta_3.7"

ENGINES = [
    ("Rista_New_Attacker",  os.path.join(BASE, "rista.exe")),
    ("Rista_Stable_HCE",    os.path.join(BASE, "rista_STABLE_2026-09-13_HCE.exe")),
    ("Rista_NNUE",          os.path.join(BASE, "rista_NNUE_2026-09-13.exe")),
    ("Rista_Before_Fix",    os.path.join(BASE, "rista_HCE_BEFORE_statehistory_fix.exe")),
    ("Rista_Stable_Sep12",  os.path.join(BASE, "rista_STABLE_2026-09-12.exe")),
]

GAMES_PER_PAIR = 4    # chan -> luon phien mau
TIME_LIMIT     = 0.5  # giay / nuoc
HASH_MB        = 32

LOG_FILE = os.path.join(BASE, "tournament_results.txt")

def log(msg=""):
    print(msg, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

# Kiem tra file ton tai
valid_engines = []
for name, path in ENGINES:
    if os.path.isfile(path):
        valid_engines.append((name, path))
    else:
        print(f"[SKIP] '{name}': khong tim thay {path}", flush=True)

if len(valid_engines) < 2:
    print("Can it nhat 2 engine hop le!", flush=True)
    sys.exit(1)

n = len(valid_engines)
scores  = {name: 0.0 for name, _ in valid_engines}
wins    = {name: 0   for name, _ in valid_engines}
draws   = {name: 0   for name, _ in valid_engines}
losses  = {name: 0   for name, _ in valid_engines}
played  = {name: 0   for name, _ in valid_engines}

# Xoa file cu
with open(LOG_FILE, "w", encoding="utf-8") as f:
    f.write("")

log("=" * 60)
log("GIAI DAU NOI BO RISTA - ROUND ROBIN")
log(f"Bat dau: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
log(f"Thoi gian/nuoc: {TIME_LIMIT}s | Van/cap: {GAMES_PER_PAIR}")
log("=" * 60)
log("\nDanh sach chien binh:")
for i, (name, _) in enumerate(valid_engines, 1):
    log(f"  {i}. {name}")
log("")


def play_game(white_name, white_path, black_name, black_path, game_no):
    try:
        eng_w = chess.engine.SimpleEngine.popen_uci(white_path)
        eng_b = chess.engine.SimpleEngine.popen_uci(black_path)
        eng_w.configure({"Hash": HASH_MB})
        eng_b.configure({"Hash": HASH_MB})
    except Exception as e:
        log(f"  [ERROR] Khoi dong engine that bai: {e}")
        return None

    board  = chess.Board()
    result = None
    try:
        while not board.is_game_over(claim_draw=True):
            eng = eng_w if board.turn == chess.WHITE else eng_b
            r   = eng.play(board, chess.engine.Limit(time=TIME_LIMIT))
            board.push(r.move)
        outcome = board.outcome(claim_draw=True)
        if outcome.winner == chess.WHITE:
            result = 1.0
        elif outcome.winner == chess.BLACK:
            result = 0.0
        else:
            result = 0.5
    except Exception as e:
        log(f"  [WARN] Loi trong van {game_no}: {e} - tinh la Hoa")
        result = 0.5
    finally:
        try: eng_w.quit()
        except: pass
        try: eng_b.quit()
        except: pass
    return result


pair_count = 0
for i in range(n):
    for j in range(i + 1, n):
        nameA, pathA = valid_engines[i]
        nameB, pathB = valid_engines[j]
        pair_count += 1
        log(f"\n--- Cap {pair_count}: {nameA}  vs  {nameB} ---")

        for g in range(GAMES_PER_PAIR):
            if g % 2 == 0:
                wname, wpath, bname, bpath = nameA, pathA, nameB, pathB
            else:
                wname, wpath, bname, bpath = nameB, pathB, nameA, pathA

            res = play_game(wname, wpath, bname, bpath, g + 1)
            if res is None:
                continue

            played[wname] += 1
            played[bname] += 1

            if res == 1.0:
                scores[wname] += 1.0
                wins[wname]   += 1
                losses[bname] += 1
                outcome_str = f"THANG: {wname}"
            elif res == 0.0:
                scores[bname] += 1.0
                wins[bname]   += 1
                losses[wname] += 1
                outcome_str = f"THANG: {bname}"
            else:
                scores[wname] += 0.5
                scores[bname] += 0.5
                draws[wname]  += 1
                draws[bname]  += 1
                outcome_str = "HOA"

            log(f"  Van {g+1}: {wname}(Trang) vs {bname}(Den) -> {outcome_str}")

# Ket qua
log("\n" + "=" * 60)
log("KET QUA CHUNG CUOC - BANG XEP HANG")
log("=" * 60)

ranking = sorted(valid_engines, key=lambda x: scores[x[0]], reverse=True)

log(f"\n{'Hang':<5} {'Ten Engine':<28} {'Diem':>6} {'Van':>5} {'Thang':>6} {'Hoa':>5} {'Thua':>5} {'%':>7}")
log("-" * 65)
medals = ["#1 GOLD", "#2 SILVER", "#3 BRONZE"]
for rank, (name, _) in enumerate(ranking, 1):
    p    = played[name]
    pct  = f"{scores[name]/p*100:.1f}%" if p > 0 else "-"
    medal = medals[rank-1] if rank <= 3 else f"#{rank}"
    log(f"{medal:<10} {name:<28} {scores[name]:>6.1f} {p:>5} {wins[name]:>6} {draws[name]:>5} {losses[name]:>5} {pct:>7}")

log("")
log(f"VO DICH: {ranking[0][0]}")
log(f"A QUAN : {ranking[1][0]}")
if len(ranking) >= 3:
    log(f"HANG 3 : {ranking[2][0]}")

log(f"\nKet thuc: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
log(f"Ket qua da luu tai: {LOG_FILE}")
log("=" * 60)
