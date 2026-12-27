"""Run commands side by side, one per GPU."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch


def config_args(args):
    """Repeat this script's --config and --set options for a child process."""
    return [x for c in args.config for x in ("--config", c)] + [x for s in args.set for x in ("--set", s)]


def run_jobs(jobs, stop_after_hours=None):
    """jobs: list of argument lists for Python. Returns how many were left when time ran out."""
    todo, failed, start = list(jobs), [], time.time()
    lock = threading.Lock()

    def worker(gpu):
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        if torch.cuda.is_available():
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        while True:
            with lock:
                late = stop_after_hours and time.time() - start > stop_after_hours * 3600
                if not todo or failed or late:
                    return
                job = todo.pop(0)
                print(f"[{len(jobs) - len(todo)}/{len(jobs)}] GPU {gpu}: {' '.join(job[:7])}", flush=True)
            if subprocess.run([sys.executable, *job], env=env, cwd=Path(__file__).parent).returncode:
                failed.append(job)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, torch.cuda.device_count()))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise SystemExit(f"This job failed, so no more were started: {failed[0]}")
    return len(todo)
