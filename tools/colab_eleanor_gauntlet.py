"""
Rista 5.2 vs Eleanor 4.1 Gauntlet Runner (1,000 Games) for Google Colab & Linux.

1-Line Google Colab Usage:
!wget -q https://raw.githubusercontent.com/Nguyen-dev1506/Rista/main/tools/colab_eleanor_gauntlet.py && python colab_eleanor_gauntlet.py

Or from a cloned repo:
!git clone --depth 1 -b main https://github.com/Nguyen-dev1506/Rista.git /content/Rista && python /content/Rista/tools/colab_eleanor_gauntlet.py
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

RISTA_REPO = "https://github.com/Nguyen-dev1506/Rista.git"
RISTA_BRANCH = "main"
ELEANOR_URL = "https://github.com/rektdie/Eleanor/releases/download/v4.1/Eleanor-v4.1-AVX2"
ELEANOR_CCRL_ELO = 3589

FASTCHESS_REPO = "https://github.com/Disservin/fastchess.git"
OPENING_BOOK_URLS = (
    "https://raw.githubusercontent.com/official-stockfish/books/master/UHO_Lichess_4852_v1.epd.zip",
    "https://github.com/official-stockfish/books/raw/master/UHO_Lichess_4852_v1.epd.zip",
    "https://raw.githubusercontent.com/official-stockfish/books/master/UHO_Lichess_4852_v1.epd",
)


@dataclass
class MatchStats:
    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    elo: float | None = None
    elo_err: float | None = None
    los: float | None = None


def make_executable(path: Path) -> None:
    if os.name != "nt":
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def run_quiet(cmd: list[str], cwd: Path | None = None, label: str = "Command") -> None:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-40:])
        raise RuntimeError(f"{label} failed (exit {proc.returncode}):\n{tail}")


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Rista-Gauntlet/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if len(data) < 1024:
        raise RuntimeError(f"Downloaded file from {url} is unexpectedly small ({len(data)} bytes)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def ensure_rista(work_dir: Path) -> Path:
    repo_dir = work_dir / "Rista"
    binary_name = "rista_5.2.exe" if os.name == "nt" else "rista_5.2"
    binary_path = repo_dir / binary_name

    if binary_path.exists() and (os.name == "nt" or os.access(binary_path, os.X_OK)):
        print(f"[Setup] Reusing Rista 5.2 binary: {binary_path}")
        return binary_path.resolve()

    if not repo_dir.exists():
        print("[Setup] Cloning Rista 5.2 (main)...")
        run_quiet(
            ["git", "clone", "--depth", "1", "-b", RISTA_BRANCH, RISTA_REPO, str(repo_dir)],
            label="Clone Rista",
        )

    nproc = max(1, os.cpu_count() or 2)
    print(f"[Setup] Compiling Rista 5.2 (EMBED_NNUE=1, -j{nproc})...")
    run_quiet(
        ["make", "EMBED_NNUE=1", f"TARGET={binary_name}", f"-j{nproc}"],
        cwd=repo_dir,
        label="Compile Rista 5.2",
    )
    if not binary_path.exists():
        raise FileNotFoundError(f"Rista binary missing after build: {binary_path}")
    make_executable(binary_path)
    return binary_path.resolve()


def ensure_eleanor(work_dir: Path) -> Path:
    binary_path = work_dir / "Eleanor-v4.1-AVX2"
    if binary_path.exists() and binary_path.stat().st_size > 1024:
        make_executable(binary_path)
        print(f"[Setup] Reusing Eleanor 4.1 binary: {binary_path}")
        return binary_path.resolve()

    print("[Setup] Downloading Eleanor 4.1 (AVX2)...")
    download_file(ELEANOR_URL, binary_path, timeout=90)
    make_executable(binary_path)
    return binary_path.resolve()


def verify_uci(binary_path: Path, name: str) -> None:
    try:
        proc = subprocess.run(
            [str(binary_path)],
            input="uci\nquit\n",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=15,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to launch {name} ({binary_path}): {exc}") from exc

    if "uciok" not in (proc.stdout or ""):
        tail = "\n".join((proc.stdout or "").splitlines()[-15:])
        raise RuntimeError(f"{name} did not respond with 'uciok' (exit {proc.returncode}):\n{tail}")
    print(f"[Check] {name} UCI OK")


def ensure_fastchess(work_dir: Path) -> Path:
    for candidate in (
        work_dir / "fastchess" / "fastchess",
        work_dir / "fastchess" / "fastchess.exe",
        Path("tools/fastchess.exe"),
        Path("tools/fastchess-windows-x86-64/app/fastchess.exe"),
    ):
        if candidate.exists() and (os.name == "nt" or os.access(candidate, os.X_OK)):
            print(f"[Setup] Reusing fastchess: {candidate}")
            return candidate.resolve()

    which_fc = shutil.which("fastchess")
    if which_fc:
        print(f"[Setup] Reusing system fastchess: {which_fc}")
        return Path(which_fc).resolve()

    fc_dir = work_dir / "fastchess"
    if not fc_dir.exists():
        print("[Setup] Cloning Disservin/fastchess...")
        run_quiet(["git", "clone", "--depth", "1", FASTCHESS_REPO, str(fc_dir)], label="Clone fastchess")

    nproc = max(1, os.cpu_count() or 2)
    print(f"[Setup] Building fastchess (-j{nproc})...")
    run_quiet(
        ["make", "-C", "app", "BINARY_PATH=../../", f"-j{nproc}"],
        cwd=fc_dir,
        label="Build fastchess",
    )
    built = fc_dir / ("fastchess.exe" if os.name == "nt" else "fastchess")
    if not built.exists():
        # Fallback if Makefile places binary in app/
        alt = fc_dir / "app" / built.name
        if alt.exists():
            built = alt
        else:
            raise FileNotFoundError(f"fastchess binary missing after build in {fc_dir}")
    make_executable(built)
    return built.resolve()


def ensure_opening_book(work_dir: Path) -> Path:
    for candidate in (
        work_dir / "UHO_Lichess_4852_v1.epd",
        Path("UHO_Lichess_4852_v1.epd"),
    ):
        if candidate.exists() and candidate.stat().st_size > 1024:
            print(f"[Setup] Reusing opening book: {candidate}")
            return candidate.resolve()

    target = work_dir / "UHO_Lichess_4852_v1.epd"
    print("[Setup] Downloading UHO_Lichess_4852_v1.epd...")
    last_err: Exception | None = None
    for url in OPENING_BOOK_URLS:
        try:
            if url.endswith(".zip"):
                zip_path = work_dir / "UHO_Lichess_4852_v1.epd.zip"
                download_file(url, zip_path, timeout=60)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    members = [m for m in zf.namelist() if m.lower().endswith(".epd")]
                    if not members:
                        raise RuntimeError("Zip archive contains no .epd file")
                    target.write_bytes(zf.read(members[0]))
                zip_path.unlink(missing_ok=True)
            else:
                download_file(url, target, timeout=60)
            return target.resolve()
        except Exception as exc:
            last_err = exc

    raise RuntimeError(f"Could not download UHO_Lichess_4852_v1.epd: {last_err}")


def elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, -elo / 400.0))


def score_to_elo(score: float) -> float:
    s = min(max(score, 1e-6), 1.0 - 1e-6)
    return -400.0 * math.log10(1.0 / s - 1.0)


def compute_wdl_elo_and_los(wins: int, losses: int, draws: int) -> tuple[float, float, float]:
    """Fallback Elo, 95% error margin, and LOS (%) from W/D/L counts."""
    n = wins + losses + draws
    if n <= 0:
        return 0.0, 0.0, 50.0

    score = (wins + 0.5 * draws) / n
    elo = score_to_elo(score)

    # Variance of single-game score in {0, 0.5, 1}
    p_w = wins / n
    p_d = draws / n
    p_l = losses / n
    var = p_w * (1.0 - score) ** 2 + p_d * (0.5 - score) ** 2 + p_l * (0.0 - score) ** 2
    std_s = math.sqrt(max(var / n, 1e-12))

    # Delta method for 95% CI (z = 1.95996)
    s_clamped = min(max(score, 1e-6), 1.0 - 1e-6)
    d_elo_ds = 400.0 / (math.log(10.0) * s_clamped * (1.0 - s_clamped))
    err = 1.959963984540054 * d_elo_ds * std_s

    z = (score - 0.5) / std_s
    los = 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return elo, err, los


def _constrained_wdl_probs(nw: float, nd: float, nl: float, target_score: float) -> tuple[float, float, float]:
    """MLE trinomial (p_W, p_D, p_L) maximizing sum(n_k * ln p_k) subject to p_W + 0.5*p_D = target_score."""
    total = nw + nd + nl
    s = min(max(target_score, 1e-6), 1.0 - 1e-6)

    lo = -total / (1.0 - s) + 1e-9
    hi = total / s - 1e-9

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        pw = nw / (total + mid * (1.0 - s))
        pd = nd / (total + mid * (0.5 - s))
        pl = nl / (total - mid * s)
        # Normalizing is exact at the root, and (pw + 0.5*pd) - s*(pw + pd + pl) is strictly decreasing in mid
        lhs = (pw + 0.5 * pd) - s * (pw + pd + pl)
        if lhs > 0.0:
            lo = mid
        else:
            hi = mid

    mid = 0.5 * (lo + hi)
    pw = nw / (total + mid * (1.0 - s))
    pd = nd / (total + mid * (0.5 - s))
    pl = nl / (total - mid * s)
    norm = pw + pd + pl
    return pw / norm, pd / norm, pl / norm


def compute_wdl_llr(wins: int, losses: int, draws: int, elo0: float = 0.0, elo1: float = 50.0) -> float:
    """Compute trinomial WDL SPRT Log-Likelihood Ratio (LLR) for H0=elo0 vs H1=elo1."""
    n = wins + losses + draws
    if n == 0:
        return 0.0

    # Light continuity floor only when a bucket is empty to avoid log(0)
    nw = float(wins) if wins > 0 else 0.5
    nd = float(draws) if draws > 0 else 0.5
    nl = float(losses) if losses > 0 else 0.5

    p0 = _constrained_wdl_probs(nw, nd, nl, elo_to_score(elo0))
    p1 = _constrained_wdl_probs(nw, nd, nl, elo_to_score(elo1))

    return (
        wins * math.log(p1[0] / p0[0])
        + draws * math.log(p1[1] / p0[1])
        + losses * math.log(p1[2] / p0[2])
    )


_RE_FASTCHESS_ELO = re.compile(r"Elo:\s*([+-]?\d+(?:\.\d+)?|inf|-inf|nan)\s*\+/-\s*(\d+(?:\.\d+)?|inf|nan)", re.I)
_RE_CUTECHESS_ELO = re.compile(r"Elo difference:\s*([+-]?\d+(?:\.\d+)?|inf|-inf|nan)\s*\+/-\s*(\d+(?:\.\d+)?|inf|nan)", re.I)
_RE_LOS = re.compile(r"LOS:\s*([+-]?\d+(?:\.\d+)?|inf|-inf|nan)\s*%", re.I)
_RE_FASTCHESS_WDL = re.compile(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)", re.I)
_RE_CUTECHESS_WDL = re.compile(r"Score of .+?:\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d+)\s*\[[^\]]+\]\s*(\d+)", re.I)


def _parse_float(token: str) -> float | None:
    try:
        val = float(token)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def parse_fastchess_line(line: str, stats: MatchStats) -> bool:
    """Update MatchStats from one line of fastchess output. Returns True when a block's WDL line arrives."""
    m_elo = _RE_FASTCHESS_ELO.search(line) or _RE_CUTECHESS_ELO.search(line)
    if m_elo:
        stats.elo = _parse_float(m_elo.group(1))
        stats.elo_err = _parse_float(m_elo.group(2))

    m_los = _RE_LOS.search(line)
    if m_los:
        stats.los = _parse_float(m_los.group(1))

    m_fc = _RE_FASTCHESS_WDL.search(line)
    if m_fc:
        stats.games = int(m_fc.group(1))
        stats.wins = int(m_fc.group(2))
        stats.losses = int(m_fc.group(3))
        stats.draws = int(m_fc.group(4))
        return True

    m_cc = _RE_CUTECHESS_WDL.search(line)
    if m_cc:
        stats.wins = int(m_cc.group(1))
        stats.losses = int(m_cc.group(2))
        stats.draws = int(m_cc.group(3))
        stats.games = int(m_cc.group(4))
        return True

    return False


def format_live_line(stats: MatchStats, total_games: int, elo0: float, elo1: float) -> str:
    fb_elo, fb_err, fb_los = compute_wdl_elo_and_los(stats.wins, stats.losses, stats.draws)
    elo = stats.elo if stats.elo is not None else fb_elo
    err = stats.elo_err if stats.elo_err is not None else fb_err
    los = stats.los if stats.los is not None else fb_los
    llr = compute_wdl_llr(stats.wins, stats.losses, stats.draws, elo0=elo0, elo1=elo1)
    est_ccrl = round(ELEANOR_CCRL_ELO + elo)

    return (
        f"[Games {stats.games}/{total_games}] "
        f"W={stats.wins} L={stats.losses} D={stats.draws} | "
        f"Elo: {elo:+.1f} (+/-{err:.1f}) | "
        f"LOS: {los:.1f}% | "
        f"LLR[{elo0:g},{elo1:g}]: {llr:+.2f} | "
        f"Est. CCRL: {est_ccrl}"
    )


def format_final_box(stats: MatchStats, elo0: float, elo1: float) -> str:
    fb_elo, fb_err, fb_los = compute_wdl_elo_and_los(stats.wins, stats.losses, stats.draws)
    elo = stats.elo if stats.elo is not None else fb_elo
    err = stats.elo_err if stats.elo_err is not None else fb_err
    los = stats.los if stats.los is not None else fb_los
    llr = compute_wdl_llr(stats.wins, stats.losses, stats.draws, elo0=elo0, elo1=elo1)
    score_pct = ((stats.wins + 0.5 * stats.draws) / stats.games * 100.0) if stats.games > 0 else 0.0
    est_ccrl = round(ELEANOR_CCRL_ELO + elo)

    lines = [
        f"Rista 5.2 vs Eleanor 4.1 ({stats.games} games)",
        f"W / L / D          : {stats.wins} / {stats.losses} / {stats.draws}",
        f"Score %            : {score_pct:.2f}%",
        f"Elo (+/- err)      : {elo:+.1f} (+/-{err:.1f})",
        f"LOS %              : {los:.1f}%",
        f"LLR [{elo0:g}, {elo1:g}]      : {llr:+.2f}",
        f"Estimated CCRL Elo : {est_ccrl} (+/-{err:.1f})  [base Eleanor 4.1 = {ELEANOR_CCRL_ELO}]",
    ]
    width = max(len(line) for line in lines) + 4
    border = "+" + "-" * (width - 2) + "+"
    body = [f"| {line.ljust(width - 4)} |" for line in lines]
    return "\n".join([border, *body, border])


def run_gauntlet(
    fastchess_bin: Path,
    rista_bin: Path,
    eleanor_bin: Path,
    book_path: Path,
    rounds: int,
    games_per_round: int,
    concurrency: int,
    interval: int,
    elo0: float,
    elo1: float,
) -> MatchStats:
    total_games = rounds * games_per_round
    cmd = [
        str(fastchess_bin),
        "-engine", f"cmd={rista_bin}", "name=Rista_5.2",
        "-engine", f"cmd={eleanor_bin}", "name=Eleanor_4.1",
        "-each", "tc=1+0.02", "option.Hash=16", "option.Threads=1", "option.OwnBook=false",
        "-openings", f"file={book_path}", "format=epd", "order=random",
        "-games", str(games_per_round),
        "-rounds", str(rounds),
        "-concurrency", str(concurrency),
        "-ratinginterval", str(interval),
        "-repeat",
        "-recover",
    ]

    print(
        f"[Match] Starting {total_games} games "
        f"(tc=1+0.02, Hash=16, Threads=1, concurrency={concurrency})..."
    )

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    stats = MatchStats()
    last_printed_games = 0
    recent_lines: list[str] = []

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        recent_lines.append(line)
        if len(recent_lines) > 40:
            recent_lines.pop(0)

        if line.startswith(("Started game", "Finished game")):
            continue

        updated = parse_fastchess_line(line, stats)
        if updated and stats.games > last_printed_games and (
            stats.games - last_printed_games >= interval or stats.games >= total_games
        ):
            print(format_live_line(stats, total_games, elo0=elo0, elo1=elo1), flush=True)
            last_printed_games = stats.games

    ret = proc.wait()
    if ret != 0:
        tail = "\n".join(recent_lines)
        raise RuntimeError(f"fastchess exited with code {ret}:\n{tail}")

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Rista 5.2 vs Eleanor 4.1 1,000-game gauntlet")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/gauntlet" if Path("/content").exists() and os.name != "nt" else "./gauntlet_work"))
    parser.add_argument("--rounds", type=int, default=500, help="Number of 2-game rounds (default: 500 -> 1000 games)")
    parser.add_argument("--games", type=int, default=2, help="Games per round (default: 2)")
    parser.add_argument("--interval", type=int, default=20, help="Live progress interval in games (default: 20)")
    parser.add_argument("--concurrency", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--elo0", type=float, default=0.0, help="LLR null hypothesis Elo (default: 0)")
    parser.add_argument("--elo1", type=float, default=50.0, help="LLR alt hypothesis Elo (default: 50)")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    rista_bin = ensure_rista(work_dir)
    eleanor_bin = ensure_eleanor(work_dir)
    verify_uci(rista_bin, "Rista 5.2")
    verify_uci(eleanor_bin, "Eleanor 4.1")

    fastchess_bin = ensure_fastchess(work_dir)
    book_path = ensure_opening_book(work_dir)

    stats = run_gauntlet(
        fastchess_bin=fastchess_bin,
        rista_bin=rista_bin,
        eleanor_bin=eleanor_bin,
        book_path=book_path,
        rounds=args.rounds,
        games_per_round=args.games,
        concurrency=args.concurrency,
        interval=args.interval,
        elo0=args.elo0,
        elo1=args.elo1,
    )

    print()
    print(format_final_box(stats, elo0=args.elo0, elo1=args.elo1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
