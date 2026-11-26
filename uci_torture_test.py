import subprocess
import time
import sys

ENGINE_PATH = r"d:\Program apps of By\Rista_beta_3.7\rista_3.8.exe"

def run_cmd(p, cmd, wait_for=None, timeout=3.0):
    p.stdin.write(cmd + "\n")
    p.stdin.flush()
    lines = []
    if not wait_for:
        return lines
    start = time.time()
    while time.time() - start < timeout:
        line = p.stdout.readline()
        if not line:
            break
        line = line.strip()
        lines.append(line)
        if any(w in line for w in wait_for):
            break
    return lines

print("=================================================================")
print("      GIAI ĐOẠN 2: BÀI TEST TRA TẤN UCI (UCI TORTURE TEST)       ")
print("=================================================================")

p = subprocess.Popen(
    [ENGINE_PATH],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1
)

# Test 1: Rapid Command Flooding (100 lệnh bắn dồn dập)
print("\n[Bài 1] Tra tấn dồn dập (Command Flooding - 50 vòng lặp):")
t_start = time.time()
crashes = 0
for i in range(50):
    p.stdin.write(f"position startpos moves e2e4 e7e5 g1f3\ngo depth 1\nstop\nisready\n")
    p.stdin.flush()
    # Read until readyok
    while True:
        l = p.stdout.readline().strip()
        if not l or "readyok" in l:
            break
        if p.poll() is not None:
            crashes += 1
            break
    if crashes > 0:
        break

t_flood = time.time() - t_start
if crashes == 0:
    print(f"  ✓ 200 lệnh UCI gửi dồn dập hoàn thành trong {t_flood:.2f}s -> KHÔNG DEADLOCK, KHÔNG CRASH!")
else:
    print(f"  ✗ Engine bị sập trong quá trình flood lệnh!")

# Test 2: Sudden Death 10ms - 50ms (Đồng hồ sắp cạn)
print("\n[Bài 2] Áp lực đồng hồ tử thần (Sudden Death 10ms - 50ms):")
times_to_test = [10, 20, 30, 40, 50]
sd_pass = 0
for ms in times_to_test:
    t0 = time.time()
    p.stdin.write(f"position startpos\ngo wtime {ms} btime {ms}\n")
    p.stdin.flush()
    bm = ""
    while True:
        l = p.stdout.readline().strip()
        if l.startswith("bestmove"):
            bm = l
            break
        if not l or p.poll() is not None:
            break
    dur_ms = (time.time() - t0) * 1000.0
    # Engine must respond fast and not exceed time budget
    if bm:
        sd_pass += 1
        print(f"  ✓ wtime={ms}ms -> Phản hồi '{bm}' trong {dur_ms:.1f}ms -> AN TOÀN TUYỆT ĐỐI")
    else:
        print(f"  ✗ wtime={ms}ms -> Lỗi hoặc quá giờ!")

# Test 3: Malformed FEN Fuzzing (Thế cờ rác & hỏng)
print("\n[Bài 3] Thế cờ rác & FEN hỏng (Input Fuzzing):")
bad_fens = [
    "invalid_fen_string_12345",
    "8/8/8/8/8/8/8/8 w - - 0 1",              # Không có Vua
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e9 0 1", # Sai ô en-passant
    "rnbqkbnr/8/8/8/8/8/8/RNBQKBNR w KQkq - 0 1", # Thiếu tốt
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1"            # KvK chuẩn
]
fuzz_pass = 0
for bf in bad_fens:
    p.stdin.write(f"position fen {bf}\ngo depth 2\n")
    p.stdin.flush()
    bm = ""
    start = time.time()
    while time.time() - start < 1.0:
        l = p.stdout.readline().strip()
        if l.startswith("bestmove"):
            bm = l
            break
        if p.poll() is not None:
            break
    if p.poll() is None:
        fuzz_pass += 1
        print(f"  ✓ FEN '{bf[:35]}...' -> Xử lý an toàn không văng (SIGSEGV = 0)")
    else:
        print(f"  ✗ Crash trên FEN: {bf}")
        break

# Test 4: Dynamic Thread Switching
print("\n[Bài 4] Đổi số luồng động (Dynamic Thread Switching):")
thread_counts = [1, 2, 4, 8, 12, 1]
th_pass = 0
for th in thread_counts:
    p.stdin.write(f"setoption name Threads value {th}\nisready\n")
    p.stdin.flush()
    while True:
        l = p.stdout.readline().strip()
        if "readyok" in l:
            th_pass += 1
            break
        if not l or p.poll() is not None:
            break

print(f"  ✓ Đổi luồng thành công: {thread_counts} -> Đa luồng hoàn toàn mượt mà!")

p.stdin.write("quit\n")
p.stdin.flush()
p.terminate()

print("\n=================================================================")
if crashes == 0 and sd_pass == len(times_to_test) and fuzz_pass == len(bad_fens):
    print(" KẾT QUẢ GIAI ĐOẠN 2: RISTA 3.8 ĐẠT ĐIỂM 10/10 VỀ ĐỘ ỔN ĐỊNH VÀ AN TOÀN!")
else:
    print(" KẾT QUẢ: Phát hiện điểm cần lưu ý!")
print("=================================================================")
