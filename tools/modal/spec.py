"""Job specification: what to run, on which image, with which repository files.

A job file (``jobs/<name>.py`` or any path) defines ``JOB = Job(...)``. Only ``image`` touches
Modal; everything else is plain data, so job files load without Modal installed.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCAFFOLD = HERE.relative_to(REPO).as_posix()   # this folder, repository-relative
REMOTE_REPO = '/repo'          # repository files appear here in the container
# One shared Volume; each run lives under /<run_id>/. Override with $GPU_NORG_MODAL_VOLUME.
VOLUME = os.environ.get('GPU_NORG_MODAL_VOLUME', 'gpu-norg-runs')
VOLUME_MOUNT = '/vol'

# Modal GPU strings (https://modal.com/docs/guide/gpu). A list in --gpu means "first available".
GPUS = ('T4', 'L4', 'A10', 'L40S', 'A100-40GB', 'A100-80GB', 'H100', 'H200', 'B200')

# Never upload these from included directories.
DEFAULT_IGNORE = ['**/__pycache__/**', '**/*.pyc', '**/.venv/**', '**/*.pt', '**/*.h5',
                  '**/*.npz', '**/*.log', '**/bundle/**', '**/artifacts/**']


@dataclass
class Job:
    name: str
    image: Callable[[], object]          # () -> modal.Image (without repository files)
    command: list[str]                   # argv prefix; placeholders below
    default_args: list[str] = field(default_factory=list)
    include: list[str] = field(default_factory=list)
    ignore: list[str] = field(default_factory=lambda: list(DEFAULT_IGNORE))
    cwd: str = ''
    pythonpath: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    gpu: str | list[str] | None = 'A100-80GB'
    cpu: float = 4.0
    memory_mib: int = 32768
    attempt_timeout_s: int = 2 * 3600
    budget_hours: float = 1.0
    retries: int = 1
    retry_on_failure: bool = False
    grace_s: float = 20.0
    commit_every_s: float = 60.0
    max_parallel: int = 8
    python: str = 'python'
    notes: str = ''


PLACEHOLDERS = """\
{RUN_DIR}      task folder on the Volume (also $RUN_DIR); survives preemption, put checkpoints here
{INPUTS}       uploaded --input files (also $RUN_INPUTS)
{REPO}         repository root ('/repo' remotely)
{PYTHON}       container interpreter
{GPU_MEM_GIB}  total memory of GPU 0 in GiB, integer (0 without a GPU)
{GPU_POOL_GIB} 85 % of it, for allocator caps
{ATTEMPT}      attempt number of this task, from 1
{TASK}         task name"""


def load_job(name_or_path: str) -> Job:
    p = Path(name_or_path)
    if not p.suffix:
        p = HERE / 'jobs' / f'{name_or_path.replace("-", "_")}.py'
    if not p.exists():
        raise SystemExit(f'No job file {p}. Available: {", ".join(list_jobs())}')
    spec = importlib.util.spec_from_file_location(f'gn_job_{p.stem}', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.JOB


def list_jobs() -> list[str]:
    return sorted(p.stem for p in (HERE / 'jobs').glob('*.py') if not p.stem.startswith('_'))


def cupy_cuda13_image(extra: list[str] = ()):
    """CuPy 14.2 / CUDA 13 wheels with pinned NumPy/SciPy. Runs on T4/L4 through B200.

    The gpu_norg package itself is not installed in the image: jobs mount `src/` and put it on
    PYTHONPATH, so source edits never rebuild the image."""
    import modal
    return (modal.Image.debian_slim(python_version='3.12')
            .uv_pip_install('numpy==2.5.4', 'scipy==1.18.1', 'cupy-cuda13x==14.2.0',
                            'cuda-toolkit[cublas,cudart,cufft,curand,cusolver,cusparse,nvrtc,nvjitlink]==13.5.0',
                            *extra)
            .env({'PYTHONUNBUFFERED': '1'}))
