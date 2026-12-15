"""Run the test suite on a cloud GPU: tools/modal/mrun launch pytest --gpu L4"""
from spec import Job, cupy_cuda13_image

JOB = Job(
    name='pytest',
    image=lambda: cupy_cuda13_image(['pytest==8.4.2']),
    include=['src/gpu_norg', 'tests', 'examples', 'pyproject.toml'],
    pythonpath=['src', 'examples', 'tests'],
    command=['{PYTHON}', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests'],
    gpu='L4',
    cpu=4,
    memory_mib=32768,
    attempt_timeout_s=1800,
    budget_hours=0.5,
    retries=0,
    notes='pytest validation suite on one GPU',
)
