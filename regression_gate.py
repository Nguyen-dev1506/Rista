import queue
import subprocess
import sys
import threading
import time

ENGINE = sys.argv[1] if len(sys.argv) > 1 else r"rista.exe"

class EngineProc:
    def __init__(self, path):
        self.p = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.q = queue.Queue()
        self.t = threading.Thread(target=self._reader, daemon=True)
        self.t.start()

    def _reader(self):
        for line in self.p.stdout:
            self.q.put((time.time(), line.strip()))
        self.q.put((time.time(), None))

    def send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def read_until(self, tokens, timeout=3.0):
        lines = []
        deadline = time.time() + timeout
        while True:
            rem = deadline - time.time()
            if rem <= 0:
                return lines, False
            try:
                ts, line = self.q.get(timeout=rem)
            except queue.Empty:
                return lines, False
            if line is None:
                return lines, False
            lines.append((ts, line))
            if any(t in line for t in tokens):
                return lines, True

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=1.5)
        except Exception:
            self.p.kill()

def test_startup():
    t0 = time.time()
    e = EngineProc(ENGINE)
    e.send("uci")
    _, ok = e.read_until(["uciok"], timeout=5.0)
    e.close()
    dt = (time.time() - t0) * 1000
    print(f"[Startup] uci->quit: {dt:.1f} ms (ok={ok})")
    return ok

def test_perft():
    e = EngineProc(ENGINE)
    e.send("uci")
    e.read_until(["uciok"], timeout=5.0)
    e.send("position startpos")
    t0 = time.time()
    e.send("perft 5")
    lines, ok = e.read_until(["nodes,"], timeout=15.0)
    dt = time.time() - t0
    nodes = 0
    for _, l in lines:
        if "nodes," in l:
            # Format: "Depth 5: 4865609 nodes, 1.98 seconds"
            parts = l.split(":")
            if len(parts) >= 2:
                nodes = int(parts[1].strip().split()[0])
    nps = nodes / dt if dt > 0 else 0
    print(f"[Perft 5] nodes={nodes} (expected 4865609) time={dt:.3f}s ({nps/1e6:.2f} Mnps)")

    e.send("position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    e.send("perft 3")
    lines2, ok2 = e.read_until(["nodes,"], timeout=10.0)
    nodes2 = 0
    for _, l in lines2:
        if "nodes," in l:
            parts = l.split(":")
            if len(parts) >= 2:
                nodes2 = int(parts[1].strip().split()[0])
    print(f"[Perft Kiwipete 3] nodes={nodes2} (expected 97862)")
    e.close()
    return ok and nodes == 4865609 and ok2 and nodes2 == 97862

def test_50move_mate():
    e = EngineProc(ENGINE)
    e.send("uci")
    e.read_until(["uciok"])
    e.send("position fen 6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 99 100")
    e.send("go depth 4")
    lines, ok = e.read_until(["bestmove"], timeout=5.0)
    bm = lines[-1][1] if lines else "TIMEOUT"
    e.close()
    passed = ok and "bestmove e1e8" in bm
    print(f"[50-move mate] {bm} -> {'PASS' if passed else 'FAIL'}")
    return passed

def test_syzygy_double_empty():
    e = EngineProc(ENGINE)
    e.send("uci")
    e.read_until(["uciok"])
    e.send("setoption name SyzygyPath value ")
    e.send("setoption name SyzygyPath value ")
    e.send("isready")
    _, ok = e.read_until(["readyok"], timeout=2.0)
    e.close()
    print(f"[Syzygy double empty] -> {'PASS' if ok else 'FAIL'}")
    return ok

def test_zero_time_limits():
    all_ok = True
    for cmd in ["go movetime 0", "go wtime 0 btime 0", "go nodes 0"]:
        e = EngineProc(ENGINE)
        e.send("uci")
        e.read_until(["uciok"])
        e.send("position startpos")
        e.send(cmd)
        lines, ok = e.read_until(["bestmove"], timeout=1.5)
        bm = lines[-1][1] if lines else "TIMEOUT"
        e.close()
        if not ok or not bm.startswith("bestmove"):
            all_ok = False
        print(f"[Zero limit '{cmd}'] -> {bm} ({'PASS' if ok else 'FAIL'})")
    return all_ok

def test_go_infinite_kvk():
    e = EngineProc(ENGINE)
    e.send("uci")
    e.read_until(["uciok"])
    e.send("position fen 4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    e.send("go infinite")
    lines_early, hit_early = e.read_until(["bestmove"], timeout=0.35)
    t_stop = time.time()
    e.send("stop")
    lines_after, hit_after = e.read_until(["bestmove"], timeout=1.5)
    e.close()

    # Also test go infinite on startpos with OwnBook=true (default)
    e2 = EngineProc(ENGINE)
    e2.send("uci")
    e2.read_until(["uciok"])
    e2.send("position startpos")
    e2.send("go infinite")
    _, hit_early2 = e2.read_until(["bestmove"], timeout=0.35)
    e2.send("stop")
    _, hit_after2 = e2.read_until(["bestmove"], timeout=1.5)
    e2.close()

    passed = (not hit_early) and hit_after and (not hit_early2) and hit_after2
    print(f"[go infinite KvK+OwnBook] kvk=({hit_early},{hit_after}) book=({hit_early2},{hit_after2}) -> {'PASS' if passed else 'FAIL'}")
    return passed

def test_bad_fens_and_flood():
    e = EngineProc(ENGINE)
    e.send("uci")
    e.read_until(["uciok"])
    e.send("setoption name Move Overhead value 50")
    e.send("isready")
    _, ok1 = e.read_until(["readyok"], timeout=2.0)
    bad_fens = [
        "invalid_fen",
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e9 0 1",
        "4k3/8/8/8/8/P7/8/4K3 w - - 0 1",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "P3k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1",
    ]
    e.send("position startpos")
    for bf in bad_fens:
        e.send(f"position fen {bf}")
        e.send("go depth 2")
        lines, ok = e.read_until(["bestmove"], timeout=2.0)
        if not ok or any("e2e8" in l for _, l in lines):
            print(f"[Bad FEN] FAIL on {bf}")
            e.close()
            return False
    for _ in range(30):
        e.send("position startpos moves e2e4 e7e5\ngo depth 1\nstop\nisready")
        _, ok = e.read_until(["readyok"], timeout=2.0)
        if not ok:
            print("[Flood] FAIL")
            e.close()
            return False
    e.close()
    print(f"[Bad FENs + Flood] -> {'PASS' if ok1 else 'FAIL'}")
    return ok1

if __name__ == "__main__":
    print(f"=== REGRESSION GATE: {ENGINE} ===")
    results = [
        ("startup", test_startup()),
        ("perft", test_perft()),
        ("50move_mate", test_50move_mate()),
        ("syzygy_empty", test_syzygy_double_empty()),
        ("zero_time", test_zero_time_limits()),
        ("go_infinite_kvk", test_go_infinite_kvk()),
        ("bad_fens_flood", test_bad_fens_and_flood()),
    ]
    passed = sum(1 for _, r in results if r)
    print(f"=== SUMMARY: {passed}/{len(results)} PASSED ===")
    sys.exit(0 if passed == len(results) else 1)
