"""Solve one NPZ impurity problem on a cloud GPU: tools/modal/mrun launch gpu-norg --gpu H100! --input problem.npz"""
from spec import Job, cupy_cuda13_image

JOB = Job(
    name='gpu-norg',
    image=cupy_cuda13_image,
    include=['src/gpu_norg'],
    pythonpath=['src'],
    command=['{PYTHON}', '-m', 'gpu_norg.cli', '{INPUTS}/problem.npz', '{RUN_DIR}/solution.npz', '--json', '{RUN_DIR}/summary.json'],
    default_args=['--nact', '8', '--emax', '5', '--backend', 'gpu'],
    env={'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
    gpu='H100',
    cpu=4,
    memory_mib=65536,
    attempt_timeout_s=3600,
    budget_hours=1.0,
    retries=0,
    commit_every_s=300,
    notes='solve one NPZ impurity problem with gpu-norg',
)
