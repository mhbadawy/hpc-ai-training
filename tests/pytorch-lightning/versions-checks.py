import sys
import argparse
from pathlib import Path
from typing import TextIO

_TESTS_DIR = Path(__file__).resolve().parent.parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from utils import versions_checks_utils

# ─── Run All Checks ───────────────────────────────────────────────────────

def run_dependency_checks(log,strict: bool = True):
    checks = [
        ("Python version",              versions_checks_utils.check_python_version),
        ("NumPy compatibility",         versions_checks_utils.check_numpy_compatibility),
        ("collections.abc aliases",     versions_checks_utils.check_collections_abc_aliases),
        ("Torch ↔ Lightning versions",  versions_checks_utils.check_torch_lightning_compatibility),
    ]
    stream: TextIO = log if log is not None else sys.stdout

    passed, failed = [], []

    for name, fn in checks:
        try:
            fn(stream)
            passed.append(name)
            print(f"  ✓ {name}",file=stream,flush=True)
        except EnvironmentError as e:
            failed.append((name, str(e)))
            print(f"  ✗ {name}\n    {e}",file=stream,flush=True)

    print(f"\n{'='*55}",file=stream,flush=True)
    print(f"  {len(passed)}/{len(checks)} checks passed",file=stream,flush=True)
    print(f"{'='*55}",file=stream,flush=True)

    if failed and strict:
        summary = "\n\n".join(f"[{n}]\n{msg}" for n, msg in failed)
        print(f"\nDependency checks failed:\n\n{summary}", file=stream, flush=True)
        raise EnvironmentError()
   


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(
        description="Run a version check test suite for lightning environment to insure sanitized installation",
    )
    parser.add_argument(
        "log_file",
        type=Path,
        help="Path to the log file for runner messages (UTF-8 text).",
    )
    args = parser.parse_args()
    with args.log_file.open("w", encoding="utf-8") as log_f:  
        run_dependency_checks(log_f,strict=True)

