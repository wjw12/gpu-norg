"""Run `benchmarks/bench.py` tasks on Modal cloud GPUs.

Example:
    tools/modal/mrun launch bench --gpu H100! --tasks benchmarks/tasks/h100.json
"""
from spec import Job, cupy_cuda13_image

JOB = Job(
    name='bench',
    image=cupy_cuda13_image,
    include=['src/gpu_norg', 'examples', 'benchmarks/bench.py', 'benchmarks/exact_references.json'],
    pythonpath=['src', 'examples'],
    command=['{PYTHON}', 'benchmarks/bench.py', '{RUN_DIR}'],
    default_args=['--tag', 'smoke', '--suite', 'truncation', '--problem', '12-odd', '--nact', '8', '--emax', '3'],
    env={'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
    gpu='H100',
    cpu=4,
    memory_mib=65536,
    attempt_timeout_s=2400,
    budget_hours=0.75,
    retries=0,
    commit_every_s=300,
    max_parallel=6,
    notes='gpu-norg accuracy, causality, scaling, and complex-twist benchmark suite',
)
