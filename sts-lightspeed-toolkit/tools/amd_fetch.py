"""Fetch the latest AMD Radeon Cloud checkpoint over the rc-tunnel HTTP export.

The instance serves /workspace/export over a tunnel:
    weights.pt      -> /workspace/runs/silent_a0/weights.pt      (symlink)
    train_state.pt  -> /workspace/runs/silent_a0/train_state.pt  (symlink)

This script downloads weights.pt, reads its step/ascension, downloads train_state.pt,
checks that the two agree, verifies the agent state dict, and stores both under
runs/amd_checkpoints/<step>/.  A tiny state file avoids re-downloading the same step.

    python tools/amd_fetch.py
    python tools/amd_fetch.py --base-url https://rc-... --out runs/amd_checkpoints
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "runs" / "amd_monitor_config.json"
DEFAULT_OUT = ROOT / "runs" / "amd_checkpoints"
EXPECTED_PARAMS = 4_320_000  # the 4-layer d=256 Transformer has about 4.32M trainable parameters;
                             # the state dict also holds buffers (RunningNorm etc.), so its tensor count is larger (~9.3M)


def head(url: str):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers.get("Content-Length", 0)), r.headers.get("Last-Modified")


def download(url: str, dst: Path, retries: int = 3):
    dst.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(1, retries + 1):
        tmp = dst.with_suffix(dst.suffix + f".part{attempt}")
        try:
            t0 = time.perf_counter()
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            dt = time.perf_counter() - t0
            size = tmp.stat().st_size
            expected = int(r.headers.get("Content-Length", 0))
            if expected and size != expected:
                raise IOError(f"partial download: {size} != {expected}")
            tmp.replace(dst)
            return size, dt
        except Exception as e:      # noqa: BLE001 - report and retry
            last = e
            try:
                tmp.unlink()
            except OSError:
                pass
            if attempt < retries:
                time.sleep(3)
    raise last


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_log(base: str, out: Path):
    """The run's log.jsonl is small; keep a local copy and the last train/eval rows."""
    url = base + "/log.jsonl"
    try:
        download(url, out / "latest_log.jsonl", retries=2)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    rows = []
    for line in (out / "latest_log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass        # the last line can be mid-write
    latest = next((r for r in reversed(rows) if "eval" not in r), None)
    evals = {}
    for r in rows:
        if "eval" in r:
            evals[(r.get("asc"), r.get("eval"))] = r
    return {"latest": latest, "evals": evals}


def log_summary(log):
    if not log:
        return "no log yet"
    parts = []
    t = log.get("latest")
    if t:
        parts.append(f"train step {t.get('step', 0):,} {t.get('sps', 0):,.0f}/s update {t.get('update_s', 0):.1f}s micro {t.get('micro')}")
    for asc in sorted({k[0] for k in log["evals"] if k[0] is not None}):
        e = [log["evals"].get((asc, mode)) for mode in ("sampled", "greedy")]
        e = [x for x in e if x]
        if e:
            parts.append(f"A{asc} " + " / ".join(f"{x['eval']} floor {x.get('floor', 0):.2f} win {x.get('win', 0):.0%}" for x in e))
    return "; ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--base-url", default=None, help="tunnel base URL (overrides the config)")
    ap.add_argument("--out", default=None, help="local checkpoint root (overrides the config)")
    ap.add_argument("--log", default=str(ROOT / "runs" / "amd_monitor.log"))
    a = ap.parse_args()

    cfg = {}
    cp = Path(a.config)
    if cp.is_file():
        cfg = json.loads(cp.read_text(encoding="utf-8"))
    base = (a.base_url or cfg.get("base_url") or "").rstrip("/")
    out = Path(a.out or cfg.get("out") or DEFAULT_OUT)
    if not base:
        raise SystemExit(f"no base URL: pass --base-url or write {cp}")
    log_path = Path(a.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def say(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    state_path = out / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    last_step = int(state.get("step", 0))

    weights_url = base + "/weights.pt"
    train_url = base + "/train_state.pt"
    try:
        wsize, _ = head(weights_url)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            say("skip: weights.pt not written yet (no 1M checkpoint)")
            return 0
        raise
    if wsize == 0:
        say("skip: weights.pt is empty")
        return 0

    tmpdir = out / ".incoming"
    wpath = tmpdir / "weights.pt"
    tpath = tmpdir / "train_state.pt"
    import torch

    def pull(path, url, retries=3):
        """Download and load one file; a save in progress can leave a partial/corrupt copy."""
        last_err = None
        for attempt in range(1, retries + 1):
            size, dt = download(url, path)
            try:
                return torch.load(path, map_location="cpu", weights_only=True), size, dt
            except Exception as e:      # noqa: BLE001 - a mid-save file can fail to load
                last_err = e
                if attempt < retries:
                    time.sleep(2)
        raise last_err

    # train_state first: it is the big file, so a save during its download is usually followed by
    # an equally new weights.pt.  The remaining race window is only the short weights fetch.
    try:
        t, tsize, tdt = pull(tpath, train_url)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            say("skip: train_state.pt not written yet")
            return 0
        raise
    tstep, tasc = int(t.get("step", -1)), int(t.get("ascension", -1))
    w, size, dt = pull(wpath, weights_url)
    step, asc = int(w.get("steps", -1)), int(w.get("ascension", -1))
    agent_sd = w.get("agent") or {}
    params = sum(v.numel() for v in agent_sd.values())

    # The trainer writes weights.pt then train_state.pt; a fetch can straddle that save.  Re-pull
    # whichever side is older until both describe the same step instead of failing the whole run.
    for attempt in range(4):
        if tstep == step:
            break
        say(f"warn: checkpoint pair raced (weights {step:,}, train_state {tstep:,}), retrying")
        time.sleep(2)
        if tstep > step:
            w, size, dt = pull(wpath, weights_url)
            step, asc = int(w.get("steps", -1)), int(w.get("ascension", -1))
            agent_sd = w.get("agent") or {}
            params = sum(v.numel() for v in agent_sd.values())
        else:
            t, tsize, tdt = pull(tpath, train_url)
            tstep, tasc = int(t.get("step", -1)), int(t.get("ascension", -1))
    if tstep != step:
        say(f"error: checkpoint pair still inconsistent after retries (weights {step}, train_state {tstep})")
        return 1
    if step < 0:
        say(f"error: weights.pt has no step (keys {sorted(w)})")
        return 1
    if tasc != asc:
        say(f"error: train_state ascension {tasc} != weights ascension {asc}")
        return 1
    if not (3_000_000 <= params <= 20_000_000):
        say(f"error: unexpected state-dict tensor count {params:,}")
        return 1

    runlog = fetch_log(base, out)
    if step <= last_step:
        say(f"no new checkpoint: step {step:,} (last {last_step:,}); {log_summary(runlog)}")
        return 0

    dst = out / f"{step // 1_000_000:04d}M_{step}"
    dst.mkdir(parents=True, exist_ok=True)
    wpath.replace(dst / "weights.pt")
    tpath.replace(dst / "train_state.pt")
    wsha = sha256(dst / "weights.pt")
    tsha = sha256(dst / "train_state.pt")

    summary = log_summary(runlog)
    meta = {
        "step": step,
        "ascension": asc,
        "params": params,
        "log_summary": summary,
        "weights_bytes": size,
        "weights_sha256": wsha,
        "train_state_bytes": tsize,
        "train_state_sha256": tsha,
        "weights_speed_mb_s": round(size / dt / 1e6, 2) if dt else None,
        "train_state_speed_mb_s": round(tsize / tdt / 1e6, 2) if tdt else None,
        "source": base,
        "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    state_path.write_text(json.dumps({"step": step, "dir": str(dst), **meta}, indent=1), encoding="utf-8")
    say(f"ok: step {step:,} A{asc} -> {dst} weights {size/1e6:.1f}MB train_state {tsize/1e6:.1f}MB "
        f"({size/dt/1e6:.1f}/{tsize/tdt/1e6:.1f} MB/s, {params:,} params); {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
