import ctypes
from ctypes import wintypes
import json
import math
import os
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog
import webview

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mini_match_config.json")
FASTCHESS_PATH = os.path.join(BASE_DIR, "tools", "fastchess.exe")

DEFAULT_CONFIG = {
    "engine1": os.path.join(BASE_DIR, "release", "rista-4-win-x64-avx2.exe"),
    "engine2": os.path.join(BASE_DIR, "release", "rista-3.9-win-x64-avx2.exe"),
    "threads": 1,
    "concurrency": 2,
    "tc": "0.5+0.01",
    "games": 20,
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                cfg.update(data)
        except Exception:
            pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def apply_rounded_window(title="Rista Mini Match", radius=32):
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w > 0 and h > 0:
            rgn = gdi32.CreateRoundRectRgn(0, 0, w + 1, h + 1, radius, radius)
            user32.SetWindowRgn(hwnd, rgn, True)
    except Exception:
        pass


HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<style>
  :root {
    --bg: #0c0e12;
    --surface: #13161d;
    --surface-2: #191d26;
    --border: #252b38;
    --text: #e6edf3;
    --muted: #7d8590;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --win: #3fb950;
    --draw: #8b949e;
    --loss: #60a5fa;
    --danger: #f85149;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; user-select: none; }
  html, body {
    width: 100%; height: 100%;
    background: var(--bg);
    overflow: hidden;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    color: var(--text);
  }
  .shell {
    width: 100%; height: 100%;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 16px;
    display: flex;
    flex-direction: column;
    padding: 10px 13px 11px 13px;
    gap: 8px;
  }
  .topbar {
    display: flex;
    align-items: center;
    gap: 8px;
    height: 18px;
  }
  .lights {
    display: flex;
    gap: 7px;
    align-items: center;
    flex-shrink: 0;
  }
  .drag-area {
    flex: 1;
    height: 100%;
    cursor: grab;
  }
  .dot-btn {
    width: 11px; height: 11px;
    border-radius: 50%;
    border: none;
    cursor: pointer;
    transition: transform 0.12s ease, filter 0.12s ease, box-shadow 0.15s ease;
  }
  .dot-btn:hover { transform: scale(1.18); filter: brightness(1.15); }
  .dot-red { background: #ff5f57; }
  .dot-yellow { background: #febc2e; }
  .dot-green { background: #28c840; }
  .dot-green.pinned { box-shadow: 0 0 0 2px rgba(40, 200, 64, 0.35); }

  .status-pill {
    display: flex;
    align-items: center;
    gap: 5px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 10px;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 2px 7px;
    border-radius: 999px;
    flex-shrink: 0;
  }
  .status-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--muted);
  }
  .status-dot.running {
    background: var(--win);
    box-shadow: 0 0 8px var(--win);
    animation: pulse 1.2s infinite;
  }
  .status-dot.error { background: var(--danger); }
  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.35; }
  }

  .board {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 9px 10px 7px 10px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .score-grid {
    display: grid;
    grid-template-columns: 1fr 0.65fr 1fr;
    align-items: center;
    text-align: center;
    gap: 4px;
  }
  .score-col {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 1px;
    min-width: 0;
  }
  .eng-label {
    font-size: 10.5px;
    font-weight: 600;
    color: var(--muted);
    max-width: 100%;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .eng-label.e1 { color: var(--win); }
  .eng-label.e2 { color: var(--loss); }

  .odo {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 28px;
    font-weight: 700;
    line-height: 1.15;
    height: 1.15em;
    overflow: hidden;
    letter-spacing: -0.5px;
  }
  .odo.draw { color: var(--draw); font-size: 22px; }
  .digit-slot {
    display: inline-block;
    height: 1.15em;
    overflow: hidden;
  }
  .digit-strip {
    display: flex;
    flex-direction: column;
    transition: transform 0.42s cubic-bezier(0.22, 1, 0.36, 1);
    will-change: transform;
  }
  .digit-strip span {
    display: block;
    height: 1.15em;
    line-height: 1.15em;
  }

  .elo-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 10px;
    color: var(--muted);
    border-top: 1px solid rgba(255,255,255,0.05);
    padding-top: 5px;
  }
  .elo-val { color: var(--text); font-weight: 600; }

  .engines {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .eng-row {
    display: flex;
    align-items: center;
    gap: 6px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 4px 7px;
  }
  .badge {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 9.5px;
    font-weight: 700;
    padding: 2px 5px;
    border-radius: 5px;
    flex-shrink: 0;
  }
  .badge.b1 { background: rgba(63,185,80,0.14); color: var(--win); }
  .badge.b2 { background: rgba(96,165,250,0.14); color: var(--loss); }
  .eng-input {
    flex: 1;
    min-width: 0;
    background: transparent;
    border: none;
    outline: none;
    color: var(--text);
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 10.5px;
    user-select: text;
  }
  .browse-btn {
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--muted);
    border-radius: 6px;
    font-size: 10px;
    padding: 2px 7px;
    cursor: pointer;
    flex-shrink: 0;
  }
  .browse-btn:hover { color: var(--text); border-color: #3b4459; }

  .controls {
    display: grid;
    grid-template-columns: 0.72fr 0.78fr 1fr 0.78fr 0.95fr;
    gap: 5px;
    align-items: end;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .field label {
    font-size: 9px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.3px;
    padding-left: 2px;
  }
  .field input {
    width: 100%;
    height: 28px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11px;
    padding: 0 6px;
    outline: none;
  }
  .field input:focus { border-color: var(--accent); }

  .run-btn {
    height: 28px;
    border: none;
    border-radius: 8px;
    background: var(--accent);
    color: #fff;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
  }
  .run-btn:hover { background: var(--accent-hover); }
  .run-btn.stop { background: var(--danger); }
  .run-btn.stop:hover { background: #da3633; }
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div class="lights">
      <button class="dot-btn dot-red" title="Đóng" onclick="pywebview.api.close_app()"></button>
      <button class="dot-btn dot-yellow" title="Thu nhỏ" onclick="pywebview.api.minimize_app()"></button>
      <button class="dot-btn dot-green pinned" id="pinBtn" title="Ghim trên cùng" onclick="togglePin()"></button>
    </div>
    <div class="drag-area pywebview-drag-region"></div>
    <div class="status-pill">
      <span class="status-dot" id="statusDot"></span>
      <span id="statusText">READY</span>
    </div>
  </div>

  <div class="board">
    <div class="score-grid">
      <div class="score-col">
        <div class="eng-label e1" id="name1">Engine 1</div>
        <div class="odo win" id="odoW"></div>
      </div>
      <div class="score-col">
        <div class="eng-label">HÒA</div>
        <div class="odo draw" id="odoD"></div>
      </div>
      <div class="score-col">
        <div class="eng-label e2" id="name2">Engine 2</div>
        <div class="odo loss" id="odoL"></div>
      </div>
    </div>
    <div class="elo-bar">
      <span id="gamesInfo">0 / 0 ván</span>
      <span>Elo: <span class="elo-val" id="eloInfo">—</span></span>
    </div>
  </div>

  <div class="engines">
    <div class="eng-row">
      <span class="badge b1">E1</span>
      <input class="eng-input" id="path1" type="text" onchange="savePaths()" placeholder="Đường dẫn Engine 1...">
      <button class="browse-btn" onclick="pickEngine(1)">Chọn</button>
    </div>
    <div class="eng-row">
      <span class="badge b2">E2</span>
      <input class="eng-input" id="path2" type="text" onchange="savePaths()" placeholder="Đường dẫn Engine 2...">
      <button class="browse-btn" onclick="pickEngine(2)">Chọn</button>
    </div>
  </div>

  <div class="controls">
    <div class="field">
      <label>Luồng</label>
      <input id="threads" type="number" min="1" max="32" value="1" onchange="saveParams()">
    </div>
    <div class="field">
      <label>Cùng lúc</label>
      <input id="concurrency" type="number" min="1" max="16" value="2" onchange="saveParams()">
    </div>
    <div class="field">
      <label>Thời gian</label>
      <input id="tc" type="text" value="0.5+0.01" onchange="saveParams()">
    </div>
    <div class="field">
      <label>Số ván</label>
      <input id="games" type="number" min="1" max="2000" value="20" onchange="saveParams()">
    </div>
    <button class="run-btn" id="runBtn" onclick="toggleRun()">▶ Run</button>
  </div>
</div>

<script>
  function shortName(p) {
    if (!p) return "Chưa chọn";
    const parts = p.replace(/\\/g, "/").split("/");
    return parts[parts.length - 1].replace(/\.exe$/i, "") || "Engine";
  }

  function renderOdometer(el, value) {
    const str = String(Math.max(0, value));
    const currentSlots = el.querySelectorAll(".digit-slot");
    if (currentSlots.length !== str.length) {
      el.innerHTML = "";
      for (let i = 0; i < str.length; i++) {
        const slot = document.createElement("span");
        slot.className = "digit-slot";
        const strip = document.createElement("span");
        strip.className = "digit-strip";
        for (let d = 0; d <= 9; d++) {
          const sp = document.createElement("span");
          sp.textContent = String(d);
          strip.appendChild(sp);
        }
        slot.appendChild(strip);
        el.appendChild(slot);
      }
    }
    const slots = el.querySelectorAll(".digit-slot .digit-strip");
    for (let i = 0; i < str.length; i++) {
      const digit = parseInt(str[i], 10);
      requestAnimationFrame(() => {
        slots[i].style.transform = `translateY(-${digit * 1.15}em)`;
      });
    }
  }

  function setScore(w, d, l, total, eloStr) {
    renderOdometer(document.getElementById("odoW"), w);
    renderOdometer(document.getElementById("odoD"), d);
    renderOdometer(document.getElementById("odoL"), l);
    const played = w + d + l;
    document.getElementById("gamesInfo").textContent = `${played} / ${total} ván`;
    document.getElementById("eloInfo").textContent = eloStr || "—";
  }

  function setStatus(state, text) {
    const dot = document.getElementById("statusDot");
    const lbl = document.getElementById("statusText");
    const btn = document.getElementById("runBtn");
    dot.className = "status-dot" + (state === "running" ? " running" : state === "error" ? " error" : "");
    lbl.textContent = text;
    if (state === "running") {
      btn.textContent = "■ Stop";
      btn.classList.add("stop");
    } else {
      btn.textContent = "▶ Run";
      btn.classList.remove("stop");
    }
  }

  function applyConfig(cfg) {
    document.getElementById("path1").value = cfg.engine1 || "";
    document.getElementById("path2").value = cfg.engine2 || "";
    document.getElementById("name1").textContent = shortName(cfg.engine1);
    document.getElementById("name2").textContent = shortName(cfg.engine2);
    document.getElementById("threads").value = cfg.threads || 1;
    document.getElementById("concurrency").value = cfg.concurrency || 2;
    document.getElementById("tc").value = cfg.tc || "0.5+0.01";
    document.getElementById("games").value = cfg.games || 20;
    document.getElementById("gamesInfo").textContent = `0 / ${cfg.games || 20} ván`;
  }

  async function pickEngine(idx) {
    const cfg = await pywebview.api.pick_engine(idx);
    if (cfg) applyConfig(cfg);
  }

  async function savePaths() {
    const cfg = await pywebview.api.update_paths(
      document.getElementById("path1").value.trim(),
      document.getElementById("path2").value.trim()
    );
    if (cfg) applyConfig(cfg);
  }

  function saveParams() {
    pywebview.api.update_params(
      parseInt(document.getElementById("threads").value || "1", 10),
      parseInt(document.getElementById("concurrency").value || "2", 10),
      document.getElementById("tc").value.trim() || "0.5+0.01",
      parseInt(document.getElementById("games").value || "20", 10)
    );
  }

  async function toggleRun() {
    await savePaths();
    saveParams();
    await pywebview.api.toggle_run();
  }

  async function togglePin() {
    const pinned = await pywebview.api.toggle_pin();
    document.getElementById("pinBtn").classList.toggle("pinned", pinned);
  }

  window.addEventListener("pywebviewready", async () => {
    setScore(0, 0, 0, 20, "—");
    const cfg = await pywebview.api.get_config();
    applyConfig(cfg);
  });
</script>
</body>
</html>
"""


class Api:
    def __init__(self):
        self.window = None
        self.cfg = load_config()
        self.proc = None
        self.running = False
        self.pinned = True
        self._lock = threading.Lock()

    def get_config(self):
        return self.cfg

    def update_paths(self, e1, e2):
        self.cfg["engine1"] = str(e1).strip().strip('"')
        self.cfg["engine2"] = str(e2).strip().strip('"')
        save_config(self.cfg)
        return self.cfg

    def update_params(self, threads, concurrency, tc, games):
        self.cfg["threads"] = max(1, int(threads))
        self.cfg["concurrency"] = max(1, int(concurrency))
        self.cfg["tc"] = str(tc).strip() or "0.5+0.01"
        self.cfg["games"] = max(1, int(games))
        save_config(self.cfg)
        return self.cfg

    def pick_engine(self, idx):
        key = f"engine{idx}"
        cur = self.cfg.get(key, "")
        start_dir = os.path.dirname(cur) if cur and os.path.exists(os.path.dirname(cur)) else BASE_DIR
        selected = ""
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askopenfilename(
                parent=root,
                initialdir=start_dir,
                title=f"Chọn Engine {idx}",
                filetypes=[("Chess Engine", "*.exe"), ("All files", "*.*")],
            )
            root.destroy()
        except Exception:
            pass
        if selected:
            self.cfg[key] = os.path.normpath(selected)
            save_config(self.cfg)
        return self.cfg

    def toggle_pin(self):
        self.pinned = not self.pinned
        try:
            self.window.on_top = self.pinned
        except Exception:
            pass
        return self.pinned

    def minimize_app(self):
        try:
            self.window.minimize()
        except Exception:
            pass

    def close_app(self):
        self.stop_match()
        self.window.destroy()

    def stop_match(self):
        with self._lock:
            self.running = False
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.terminate()
                except Exception:
                    pass

    def toggle_run(self):
        if self.running:
            self.stop_match()
            self._js("setStatus('idle', 'STOPPED')")
            return
        self.start_match()

    def _js(self, code):
        try:
            self.window.evaluate_js(code)
        except Exception:
            pass

    def start_match(self):
        e1 = self.cfg.get("engine1", "")
        e2 = self.cfg.get("engine2", "")
        if not os.path.exists(FASTCHESS_PATH):
            self._js("setStatus('error', 'NO FASTCHESS')")
            return
        if not os.path.exists(e1) or not os.path.exists(e2):
            self._js("setStatus('error', 'MISSING EXE')")
            return

        threads = int(self.cfg.get("threads", 1))
        concurrency = int(self.cfg.get("concurrency", 2))
        tc = str(self.cfg.get("tc", "0.5+0.01"))
        games = int(self.cfg.get("games", 20))

        self.running = True
        self._js(f"setScore(0, 0, 0, {games}, '—')")
        self._js("setStatus('running', 'RUNNING')")

        t = threading.Thread(
            target=self._run_worker,
            args=(e1, e2, threads, concurrency, tc, games),
            daemon=True,
        )
        t.start()

    def _elo_text(self, w, d, l):
        n = w + d + l
        if n == 0:
            return "—"
        score = (w + 0.5 * d) / n
        if score <= 0.0:
            return "-∞"
        if score >= 1.0:
            return "+∞"
        elo = -400.0 * math.log10(1.0 / score - 1.0)
        return f"{elo:+.1f}"

    def _run_worker(self, e1, e2, threads, concurrency, tc, games):
        n1 = os.path.splitext(os.path.basename(e1))[0]
        n2 = os.path.splitext(os.path.basename(e2))[0]
        if n1 == n2:
            n1 = n1 + "_1"
            n2 = n2 + "_2"

        cmd = [
            FASTCHESS_PATH,
            "-engine", f"cmd={e1}", f"name={n1}", f"option.Threads={threads}", "option.Hash=16",
            "-engine", f"cmd={e2}", f"name={n2}", f"option.Threads={threads}", "option.Hash=16",
            "-each", f"tc={tc}", "proto=uci",
            "-rounds", str(games),
            "-games", "1",
            "-concurrency", str(concurrency),
            "-recover",
        ]

        w = d = l = 0
        score_re = re.compile(r"Score of .*?:\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d+)")
        fin_re = re.compile(r"Finished game \d+ \((.+?) vs (.+?)\):\s*(1-0|0-1|1/2-1/2)")

        try:
            creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            self.proc = subprocess.Popen(
                cmd,
                cwd=BASE_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            for line in self.proc.stdout:
                if not self.running:
                    break
                m_score = score_re.search(line)
                if m_score:
                    w, l, d = int(m_score.group(1)), int(m_score.group(2)), int(m_score.group(3))
                    elo = self._elo_text(w, d, l)
                    self._js(f"setScore({w}, {d}, {l}, {games}, {json.dumps(elo)})")
                    continue
                m_fin = fin_re.search(line)
                if m_fin:
                    white_name, _, res = m_fin.group(1), m_fin.group(2), m_fin.group(3)
                    if res == "1/2-1/2":
                        d += 1
                    elif (res == "1-0" and white_name == n1) or (res == "0-1" and white_name != n1):
                        w += 1
                    else:
                        l += 1
                    elo = self._elo_text(w, d, l)
                    self._js(f"setScore({w}, {d}, {l}, {games}, {json.dumps(elo)})")

            rc = self.proc.wait()
            if self.running:
                status = "DONE" if rc == 0 else f"ERR {rc}"
                state = "idle" if rc == 0 else "error"
                self._js(f"setStatus('{state}', '{status}')")
        except Exception:
            self._js("setStatus('error', 'FAILED')")
        finally:
            self.running = False


if __name__ == "__main__":
    api = Api()
    win = webview.create_window(
        "Rista Mini Match",
        html=HTML,
        js_api=api,
        width=412,
        height=302,
        resizable=False,
        frameless=True,
        transparent=False,
        background_color="#0c0e12",
        on_top=True,
        easy_drag=False,
    )
    api.window = win
    webview.start(lambda: apply_rounded_window("Rista Mini Match", 32), debug=False)
