import sys
import importlib
import importlib.metadata
from packaging.version import Version
import argparse
from pathlib import Path
from typing import TextIO

# ─── Helpers ────────────────────────────────────────────────────────────────

def get_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def assert_version(package: str,stream, min_version: str = None, max_version: str = None):
    v = get_version(package)
    if v is None:
        print(f"[MISSING] '{package}' is not installed.",file=stream,flush=True)
        raise EnvironmentError()
        
    parsed = Version(v)
    if min_version and parsed < Version(min_version):
        print(
            f"[VERSION TOO LOW] '{package}=={v}' but requires >={min_version}",file=stream,flush=True
        )
        raise EnvironmentError()
    if max_version and parsed >= Version(max_version):
        print(
            f"[VERSION TOO HIGH] '{package}=={v}' must be <{max_version}",file=stream,flush=True
        )
        raise EnvironmentError()
    return parsed


# ─── 1. Python Version ───────────────────────────────────────────────────────

def check_python_version(stream,min_major=3, min_minor=8):
    major, minor = sys.version_info[:2]
    if (major, minor) < (min_major, min_minor):
        print(
            f"[PYTHON TOO OLD] Python {major}.{minor} detected. "
            f"Requires >={min_major}.{min_minor}.\n"
            f"  Fix: Use pyenv or conda to switch to Python {min_major}.{min_minor}+",file=stream,flush=True
        )
        raise EnvironmentError()


# ─── 2. NumPy Compatibility ──────────────────────────────────────────────────

def check_numpy_compatibility(stream):
    try:
        import numpy as np
    except ImportError:
        print(
            "[MISSING] 'numpy' is not installed.\n"
            "  Fix: pip install numpy",file=stream,flush=True
        )
        raise EnvironmentError()

    numpy_version = Version(np.__version__)

    # np.bool was removed in numpy 1.24
    if numpy_version >= Version("1.24"):
        try:
            import torch
            torch_version = Version(get_version("torch") or "0.0")
            # torch < 1.13 used np.bool internally
            if torch_version < Version("1.13"):
                print(
                    f"[NUMPY INCOMPATIBLE] numpy=={np.__version__} removed 'np.bool', "
                    f"but torch=={torch_version} still uses it.\n"
                    f"  Fix: pip install 'numpy<1.24'  OR  pip install 'torch>=1.13'",file=stream,flush=True
                )
                raise EnvironmentError()
        except ImportError:
            pass  # torch not installed; caught elsewhere

    # Probe for the actual attribute error directly
    try:
        _ = np.bool  # type: ignore[attr-defined]
    except AttributeError:
        print(
            f"[NUMPY INCOMPATIBLE] numpy=={np.__version__} has removed 'np.bool'.\n"
            f"  This will break older PyTorch / other deps that reference it.\n"
            f"  Fix: pip install 'numpy<1.24'  OR upgrade torch to >=2.0",file=stream,flush=True
        )
        raise EnvironmentError()


# ─── 3. collections.abc aliases (removed from collections in Python 3.14+) ───

def check_collections_abc_aliases(stream):
    """
    ``collections.Sequence``, ``collections.Mapping``, etc. were long deprecated
    re-exports of ``collections.abc``. They are removed from the ``collections``
    module in Python 3.14+, so code must use ``collections.abc`` (or ``typing``).

    This check only fails when an installed top-level package *actually breaks on
    import* with an error consistent with that removal. Text matches in site-packages
    alone are not enough (they produce false positives, e.g. comments or unused paths).
    """
    import collections

    removed_aliases = [
        "Sequence", "Mapping", "MutableMapping", "MutableSequence",
        "Callable", "Iterable", "Iterator", "Set", "MutableSet",
    ]

    broken = [a for a in removed_aliases if not hasattr(collections, a)]
    if not broken:
        return

    suspects = _find_packages_using_collections_aliases(broken)
    if not suspects:
        return

    confirmed = _packages_failing_import_from_collections_alias_removal(suspects)
    if not confirmed:
        return

    print(
        f"[PYTHON {sys.version_info.major}.{sys.version_info.minor} COMPAT] "
        f"The 'collections' module no longer exposes these names: {broken}\n"
        f"  Import them from 'collections.abc' instead.\n"
        f"  Packages that fail to import for this reason: {sorted(confirmed)}\n"
        f"  Fix: upgrade those packages, or use Python < 3.14 until they are fixed.",file=stream,flush=True
    )
    raise EnvironmentError()


def _collections_alias_source_needles(aliases: list[str]) -> list[str]:
    """Substrings that suggest deprecated ``collections`` ABC usage (heuristic)."""
    needles = []
    for a in aliases:
        needles.append(f"collections.{a}")
        needles.append(f"from collections import {a}")
        needles.append(f"from collections import ({a}")
    return needles


def _find_packages_using_collections_aliases(aliases: list[str]) -> list[str]:
    """Heuristic scan of site-packages; results are confirmed by import, not grep alone."""
    import pkgutil
    import pathlib
    import site

    needles = _collections_alias_source_needles(aliases)
    suspect: set[str] = set()
    site_packages = site.getsitepackages()

    for site_dir in site_packages:
        base = pathlib.Path(site_dir)
        for pkg in pkgutil.iter_modules([site_dir]):
            pkg_path = base / pkg.name
            if not pkg_path.is_dir():
                continue
            for py_file in pkg_path.rglob("*.py"):
                try:
                    text = py_file.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if any(n in text for n in needles):
                    suspect.add(pkg.name)
                    break
    return list(suspect)


def _iter_exception_chain(exc: BaseException):
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def _is_collections_alias_removed_error(exc: BaseException) -> bool:
    """True if *exc* matches errors seen when ABC aliases are gone from ``collections``."""
    for e in _iter_exception_chain(exc):
        if not isinstance(
            e,
            (
                AttributeError,
                ImportError,
                ModuleNotFoundError,
                TypeError,
            ),
        ):
            continue
        msg = str(e).lower()
        if "collections" not in msg:
            continue
        if "has no attribute" in msg:
            return True
        if "cannot import name" in msg and (
            "from 'collections'" in msg or 'from "collections"' in msg
        ):
            return True
    return False


def _packages_failing_import_from_collections_alias_removal(
    package_names: list[str] | set[str],
) -> set[str]:
    """Return names in *package_names* whose ``import`` fails due to removed aliases."""
    confirmed: set[str] = set()
    for name in sorted(set(package_names)):
        try:
            importlib.import_module(name)
        except BaseException as e:
            if _is_collections_alias_removed_error(e):
                confirmed.add(name)
    return confirmed


# ─── 4. Torch ↔ Lightning Version Compatibility ──────────────────────────────

# Keep this matrix updated as you support new releases
LIGHTNING_TORCH_MATRIX = {
    "2.4": ("2.1", "2.5"),   # lightning 2.4.x needs torch >=2.1, <2.5
    "2.3": ("2.1", "2.4"),
    "2.2": ("2.0", "2.3"),
    "2.1": ("2.0", "2.2"),
    "2.0": ("2.0", "2.1"),
}

def check_torch_lightning_compatibility(stream):
    torch_ver_str = get_version("torch")
    lightning_ver_str = get_version("lightning") or get_version("pytorch-lightning")

    if not torch_ver_str:
        print(
            "[MISSING] 'torch' is not installed.\n"
            "  Fix: https://pytorch.org/get-started/locally/",file=stream,flush=True
        )
        raise EnvironmentError()
    if not lightning_ver_str:
        print(
            "[MISSING] Neither 'lightning' nor 'pytorch-lightning' is installed.\n"
            "  Fix: pip install lightning",file=stream,flush=True
        )
        raise EnvironmentError()

    torch_ver     = Version(torch_ver_str)
    lightning_ver = Version(lightning_ver_str)
    lightning_minor = f"{lightning_ver.major}.{lightning_ver.minor}"

    if lightning_minor not in LIGHTNING_TORCH_MATRIX:
        # Unknown version: do a best-effort floor check only
        if torch_ver < Version("2.0"):
            print(
                f"[VERSION MISMATCH] lightning=={lightning_ver_str} likely requires "
                f"torch>=2.0.0, but got torch=={torch_ver_str}.\n"
                f"  Fix: pip install 'torch>=2.0'",file=stream,flush=True
            )
            raise EnvironmentError()
        return  # can't validate further; pass

    min_torch, max_torch = LIGHTNING_TORCH_MATRIX[lightning_minor]

    if torch_ver < Version(min_torch):
        print(
            f"[VERSION MISMATCH] lightning=={lightning_ver_str} requires "
            f"torch>={min_torch}, but got torch=={torch_ver_str}.\n"
            f"  Fix: pip install 'torch>={min_torch}'",file=stream,flush=True
        )
        raise EnvironmentError()
    if torch_ver >= Version(max_torch):
        print(
            f"[VERSION MISMATCH] lightning=={lightning_ver_str} is untested with "
            f"torch>={max_torch} (you have torch=={torch_ver_str}).\n"
            f"  This may still work, but expect potential instability.\n"
            f"  Fix: pin torch to <{max_torch} or upgrade lightning.",file=stream,flush=True
        )
        raise EnvironmentError()


# ─── 5. Run All Checks ───────────────────────────────────────────────────────

def run_dependency_checks(log,strict: bool = True):
    checks = [
        ("Python version",              check_python_version),
        ("NumPy compatibility",         check_numpy_compatibility),
        ("collections.abc aliases",     check_collections_abc_aliases),
        ("Torch ↔ Lightning versions",  check_torch_lightning_compatibility),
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

