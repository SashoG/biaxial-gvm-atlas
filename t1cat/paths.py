"""Where the scripts read and write their files, and the run-time settings they share.

Environment variables (all optional):
    T1_RESULTS   results folder (default: ``results/``). Set it to keep the published results untouched.
    T1_FIG_OUT   output folder of the paper figures (default: ``figures/``).
    T1_NPROC     number of worker processes of the parallel scripts (default: 4).

This module imports only the standard library, so a script can call :func:`single_thread_blas` before NumPy is
imported (the thread settings of the BLAS library are read once, at import).
"""
import os
from pathlib import Path

#: The top folder of the release (parent of the package folder ``t1cat/``).
CODE_DIR = Path(__file__).resolve().parents[1]

_BLAS_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def results_dir() -> Path:
    """Results folder: ``$T1_RESULTS`` if set, otherwise ``results/``."""
    return Path(os.environ.get("T1_RESULTS", CODE_DIR / "results"))


def atlas_dir() -> Path:
    """Folder of the atlas CSV files and of every table derived from them (``<results>/atlas``)."""
    folder = results_dir() / "atlas"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def focused_dir() -> Path:
    """Folder of the results of the focused-beam model (``<results>/focused``)."""
    folder = results_dir() / "focused"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def figures_dir() -> Path:
    """Output folder of the paper figures: ``$T1_FIG_OUT`` if set, otherwise ``figures/``."""
    return Path(os.environ.get("T1_FIG_OUT", CODE_DIR / "figures"))


def file_tag(material_name: str) -> str:
    """Registry name as used in file names: spaces become underscores, brackets are dropped.

    Example: ``"BiBO (Umemura 2007)"`` -> ``"BiBO_Umemura_2007"``.
    """
    return material_name.replace(" ", "_").replace("(", "").replace(")", "")


def atlas_csv(material_name: str, interaction: str) -> Path:
    """Raw atlas file of one Sellmeier data set and one interaction, e.g. ``<results>/atlas/CTA__II_fsf.csv``."""
    return atlas_dir() / f"{file_tag(material_name)}__{interaction}.csv"


def worker_count() -> int:
    """Number of worker processes for ``multiprocessing.Pool`` (``$T1_NPROC``, default 4)."""
    return int(os.environ.get("T1_NPROC", "4"))


def single_thread_blas() -> None:
    """Limit NumPy's BLAS/LAPACK to one thread per process.

    The parallel scripts run one worker process per core; multithreaded BLAS inside every worker would only
    oversubscribe the cores. Must be called before NumPy is imported to take effect.
    """
    for variable in _BLAS_THREAD_VARIABLES:
        os.environ[variable] = "1"
