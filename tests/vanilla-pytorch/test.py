"""
Run train.py as separate processes under multiple env configs and report success/failure.

CLI usage: write runner messages to a log file (train.py child output still goes to the terminal).

    python test.py /path/to/run.log
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import TextIO

# Directory containing this file and train.py
_SUITE_DIR = Path(__file__).resolve().parent
_TRAIN_SCRIPT = _SUITE_DIR / "train.py"
_VERSION_CHECK_SCRIPT = _SUITE_DIR / "versions-checks.py"

# Env vars merged into os.environ for each run (values must be strings).
CONFIGS: list[dict[str, str]] = [
    {
        "BATCH_SIZE": "32",
        "MAX_ITERS": "200",
        "EVAL_ITERS": "20",
        "EVAL_INTERVAL": "100",
        "DEVICE": "cpu"
    },
    {
        "BATCH_SIZE": "512",
        "MAX_ITERS": "200",
        "EVAL_ITERS": "20",
        "EVAL_INTERVAL": "100",
        "DEVICE": "cuda",
    },    
]


def run_train(env_overrides: dict[str, str]) -> subprocess.CompletedProcess:
    """
    Spawn a new Python process for train.py. Inherits current os.environ with overrides applied.
    Exit code 0 => success; non-zero => failure (mirrors train.py / Python process).
    """
    if not _TRAIN_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing train script: {_TRAIN_SCRIPT}")

    env = os.environ.copy()
    env.update(env_overrides)

    return subprocess.run(
        [sys.executable, str(_TRAIN_SCRIPT)],
        env=env,
        cwd=str(_SUITE_DIR),
        check=False,
    )


def run_gpu_config(log: TextIO | None = None,)->int:
    """
    Run train.py once. Streams child stdout/stderr to this process.
    Runner status lines are written to ``log`` (default: stdout).
    Returns 0 if all runs succeeded, 1 otherwise.
    """
    configs = CONFIGS
    stream: TextIO = log if log is not None else sys.stdout
    failures = 0

    overrides = configs[1]
    # label = f"[{i + 1}/{len(configs)}]"
    print(f"Starting train.py with env: {overrides!r}", file=stream, flush=True)

    proc = run_train(overrides)

    if proc.returncode == 0:
        print(f"SUCCESS (exit 0)", file=stream, flush=True)
    else:
        failures += 1
        print(
            f"FAILED (exit {proc.returncode})",
            file=stream,
            flush=True,
        )
        if proc.returncode == 1:
            print(
                    f"No supported gpu backend found!\nThis means that either:\n\t- your environment don't have any gpu\n\t- maybe you need to check torch-cuda\n\t- torch-cuda is installed properly\n\t- you maybe forgot to module load cuda",
                file=stream,
                flush=True,
            )
        if proc.returncode == 2:
            print(
                f"Import error occured! That can be due to pytorch or pytorch isn't installed properly in your environment",
                file=stream,
                flush=True,
            )
    
    if failures:
        print(f"Done: {failures}/{len(configs)} run(s) failed.", file=stream, flush=True)
        return 1
    print(f"Done: all {len(configs)} run(s) succeeded.", file=stream, flush=True)
    return 0


def run_cpu_config(log: TextIO | None = None,)->int:
    """
    Run train.py once. Streams child stdout/stderr to this process.
    Runner status lines are written to ``log`` (default: stdout).
    Returns 0 if all runs succeeded, 1 otherwise.
    """
    configs = CONFIGS
    stream: TextIO = log if log is not None else sys.stdout
    failures = 0

    overrides = configs[0]
    # label = f"[{i + 1}/{len(configs)}]"
    print(f"Starting train.py with env: {overrides!r}", file=stream, flush=True)

    proc = run_train(overrides)

    if proc.returncode == 0:
        print(f"SUCCESS (exit 0)", file=stream, flush=True)
    else:
        failures += 1
        print(
            f"FAILED (exit {proc.returncode})",
            file=stream,
            flush=True,
        )
        if proc.returncode == 1:
            print(
                    f"No supported gpu backend found!\nThis means that either:\n\t- your environment don't have any gpu\n\t- maybe you need to check torch-cuda\n\t- torch-cuda is installed properly\n\t- you maybe forgot to module load cuda",
                file=stream,
                flush=True,
            )
        if proc.returncode == 2:
            print(
                f"Import error occured! That can be due to pytorch or pytorch isn't installed properly in your environment",
                file=stream,
                flush=True,
            )
    
    if failures:
        print(f"Done: {failures}/{len(configs)} run(s) failed.", file=stream, flush=True)
        return 1
    print(f"Done: all {len(configs)} run(s) succeeded.", file=stream, flush=True)
    return 0

def run_all_configs(
    configs: list[dict[str, str]] | None = None,
    *,
    log: TextIO | None = None,
) -> int:
    """
    Run train.py once per config. Streams child stdout/stderr to this process.
    Runner status lines are written to ``log`` (default: stdout).
    Returns 0 if all runs succeeded, 1 otherwise.
    """
    configs = configs if configs is not None else CONFIGS
    stream: TextIO = log if log is not None else sys.stdout
    failures = 0

    for i, overrides in enumerate(configs):
        label = f"[{i + 1}/{len(configs)}]"
        print(f"{label} Starting train.py with env: {overrides!r}", file=stream, flush=True)

        proc = run_train(overrides)

        if proc.returncode == 0:
            print(f"{label} SUCCESS (exit 0)", file=stream, flush=True)
        else:
            failures += 1
            print(
                f"{label} FAILED (exit {proc.returncode})",
                file=stream,
                flush=True,
            )
            if proc.returncode == 1:
                print(
                        f"No supported gpu backend found!\nThis means that either:\n\t- your environment don't have any gpu\n\t- maybe you need to check torch-cuda\n\t- torch-cuda is installed properly\n\t- you maybe forgot to module load cuda",
                    file=stream,
                    flush=True,
                )
            if proc.returncode == 2:
                print(
                    f"Import error occured! That can be due to pytorch or pytorch isn't installed properly in your environment",
                    file=stream,
                    flush=True,
                )
    
    if failures:
        print(f"Done: {failures}/{len(configs)} run(s) failed.", file=stream, flush=True)
        return 1
    print(f"Done: all {len(configs)} run(s) succeeded.", file=stream, flush=True)
    return 0

def check_version(filename):
    with filename.open("w", encoding="utf-8") as log:
        stream: TextIO = log if log is not None else sys.stdout
        print(f"Checking versions", file=stream, flush=True)

    proc = subprocess.run(
        [sys.executable, str(_VERSION_CHECK_SCRIPT), filename],
        cwd=str(_SUITE_DIR),
        check=False,
    )

    with filename.open("a", encoding="utf-8") as log:
        stream: TextIO = log if log is not None else sys.stdout
        if proc.returncode == 0:
            print(f"Found all required packages without any conflicts SUCCESS (exit 0)", file=stream, flush=True)
        else:
            print(f"Conflicts found in packages! Resolve conflicts before working with this environment",file=stream, flush=True)
            raise EnvironmentError()
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run train.py under multiple env configs; write runner output to a log file.",
    )
    parser.add_argument(
        "log_file",
        type=Path,
        help="Path to the log file for runner messages (UTF-8 text).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Enable CPU train configuration to run"
    )
    args = parser.parse_args()
    check_version(filename=args.log_file)
    with args.log_file.open("a", encoding="utf-8") as log_f:
        if args.cpu:
            sys.exit(run_cpu_config(log=log_f))
        else:
            sys.exit(run_gpu_config(log=log_f))

