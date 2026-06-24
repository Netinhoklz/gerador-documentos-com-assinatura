"""
Auto-submit helper for the NVIDIA Nemotron challenge.

What it does (in order):
  1. (optional) Pushes the kernel to Kaggle      [--push]
  2. Polls `kaggle kernels status` every POLL_SECONDS
  3. When the run finishes, downloads outputs into ./auto_submit_output/
     and verifies submission.zip is present
  4. (optional) Submits submission.zip to the competition  [--submit]
  5. Writes a small log file with timestamps

Run it in the background and walk away:
    python auto_submit.py --push --submit --message "lr=1e-5 completion-only" &

Stop watching with Ctrl+C — already-completed work is preserved.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ----- config -----
KERNEL        = "josefreitasalvesneto/nvidia-nemotron-submission-trained"
COMPETITION   = "nvidia-nemotron-model-reasoning-challenge"
KERNEL_DIR    = Path(__file__).parent                     # has kernel-metadata.json + .ipynb
OUTPUT_DIR    = KERNEL_DIR / "auto_submit_output"
LOG_PATH      = KERNEL_DIR / "auto_submit.log"
POLL_SECONDS  = 60                                        # check every minute
MAX_WAIT_HRS  = 12                                        # safety cap


def log(msg: str) -> None:
    line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list[str], check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, check=check, capture_output=capture, text=True)


def push_kernel() -> None:
    """Push the kernel using kernel-metadata.json in KERNEL_DIR."""
    meta = KERNEL_DIR / "kernel-metadata.json"
    if not meta.exists():
        # Fall back to the tmp upload folder used during dev.
        alt = Path("C:/tmp/kernel_upload")
        if (alt / "kernel-metadata.json").exists():
            log(f"Using metadata from {alt}")
            r = run(["kaggle", "kernels", "push", "-p", str(alt)])
        else:
            raise FileNotFoundError(
                f"kernel-metadata.json not found in {KERNEL_DIR} or {alt}"
            )
    else:
        r = run(["kaggle", "kernels", "push", "-p", str(KERNEL_DIR)])
    log(r.stdout.strip())


def get_status() -> str:
    """Return one of: queued, running, complete, error, cancel*, or unknown."""
    r = run(["kaggle", "kernels", "status", KERNEL], check=False)
    out = (r.stdout + r.stderr).lower()
    for token in ("complete", "error", "cancel", "running", "queued"):
        if token in out:
            return token
    return "unknown"


def wait_for_finish() -> str:
    """Block until the kernel reaches a terminal state. Returns final status."""
    deadline = time.time() + MAX_WAIT_HRS * 3600
    last = None
    while time.time() < deadline:
        status = get_status()
        if status != last:
            log(f"status = {status}")
            last = status
        if status in {"complete", "error", "cancel"}:
            return status
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"Kernel did not finish within {MAX_WAIT_HRS}h")


def download_outputs() -> Path:
    """Download all output files; return path to submission.zip if found."""
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    r = run(["kaggle", "kernels", "output", KERNEL, "-p", str(OUTPUT_DIR)])
    log(r.stdout.strip())
    sub = OUTPUT_DIR / "submission.zip"
    if not sub.exists():
        # Sometimes Kaggle places it under a 'working/' subdir
        cand = list(OUTPUT_DIR.rglob("submission.zip"))
        if cand:
            sub = cand[0]
    if not sub.exists():
        files = [str(p.relative_to(OUTPUT_DIR)) for p in OUTPUT_DIR.rglob("*")]
        raise FileNotFoundError(
            f"submission.zip not found in downloaded outputs. Got: {files}"
        )
    log(f"submission.zip ready at {sub} ({sub.stat().st_size/1024/1024:.1f} MB)")
    return sub


def submit_to_competition(zip_path: Path, message: str) -> None:
    """Send submission.zip to the competition."""
    r = run([
        "kaggle", "competitions", "submit",
        "-c", COMPETITION,
        "-f", str(zip_path),
        "-m", message,
    ], check=False)
    out = (r.stdout or "") + (r.stderr or "")
    log(out.strip())
    if r.returncode != 0:
        raise RuntimeError(f"Competition submit failed (returncode={r.returncode})")
    # Print the leaderboard view of the latest submission
    r2 = run(["kaggle", "competitions", "submissions", "-c", COMPETITION], check=False)
    log("Recent submissions:\n" + (r2.stdout or "").strip())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--push",    action="store_true",
                   help="Push the kernel to Kaggle before polling.")
    p.add_argument("--submit",  action="store_true",
                   help="After download, submit submission.zip to the competition.")
    p.add_argument("--message", default=None,
                   help="Submission message (defaults to timestamp + kernel ref).")
    p.add_argument("--poll",    type=int, default=POLL_SECONDS,
                   help=f"Polling interval in seconds (default {POLL_SECONDS}).")
    p.add_argument("--no-download", action="store_true",
                   help="Skip downloading outputs (just wait + report status).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    global POLL_SECONDS
    POLL_SECONDS = args.poll

    log("=" * 60)
    log(f"auto_submit start  kernel={KERNEL}")
    log(f"poll every {POLL_SECONDS}s · max wait {MAX_WAIT_HRS}h")

    if args.push:
        push_kernel()

    status = wait_for_finish()
    if status != "complete":
        log(f"FAILED — kernel ended in status '{status}'. Inspect at "
            f"https://www.kaggle.com/code/{KERNEL}")
        return 2

    if args.no_download:
        log("Done — skipping download as requested.")
        return 0

    zip_path = download_outputs()

    if args.submit:
        message = args.message or f"auto-submit {dt.datetime.now():%Y-%m-%d %H:%M}"
        submit_to_competition(zip_path, message)

    log("All done. ✓")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("Interrupted by user.")
        sys.exit(130)
    except Exception as e:
        log(f"FATAL: {type(e).__name__}: {e}")
        raise
