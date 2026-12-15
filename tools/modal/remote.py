"""Modal side: build an ephemeral App for one job and GPU choice.

Uses the class form so Modal's lifecycle hooks run: @enter once per container, @exit on normal
exit *and* on preemption (30 s grace), which stops the solver child and commits the Volume.
Each container serves one task (single_use_containers), so the exit hook belongs to that task.
"""
from __future__ import annotations

import modal

from spec import REMOTE_REPO, REPO, SCAFFOLD, VOLUME, VOLUME_MOUNT, Job


def build(job: Job, gpu):
    image = job.image()
    # The scaffold itself is always mounted; solver files are mounted next to it. copy=False:
    # files are attached at container start, so edits do not rebuild the image.
    for rel in sorted(set(job.include) | {SCAFFOLD}):
        p = REPO / rel
        if p.is_dir():
            image = image.add_local_dir(str(p), f'{REMOTE_REPO}/{rel}', ignore=job.ignore)
        else:
            image = image.add_local_file(str(p), f'{REMOTE_REPO}/{rel}')

    app = modal.App(f'mrun-{job.name}')
    volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
    retries = modal.Retries(max_retries=job.retries, initial_delay=5.0, backoff_coefficient=1.0)
    p = dict(argv=[a.replace('{PYTHON}', job.python) for a in job.command],
             cwd=f'{REMOTE_REPO}/{job.cwd}'.rstrip('/'), env=dict(job.env), pythonpath=list(job.pythonpath),
             budget_s=job.budget_hours * 3600, grace_s=job.grace_s,
             commit_every_s=job.commit_every_s, retry_on_failure=job.retry_on_failure)

    @app.cls(image=image, gpu=gpu, cpu=job.cpu, memory=job.memory_mib,
             timeout=min(job.attempt_timeout_s, 24 * 3600), retries=retries,
             volumes={VOLUME_MOUNT: volume}, single_use_containers=True,
             max_containers=job.max_parallel, scaledown_window=2,
             serialized=True, include_source=False)
    class Runner:
        @modal.enter()
        def start(self):
            import sys
            sys.path.insert(0, f'{REMOTE_REPO}/{SCAFFOLD}')
            self.attempt = None

        @modal.method()
        def run(self, run_id: str, task: dict) -> dict:
            from worker import Attempt
            vol = modal.Volume.from_name(VOLUME)
            env = {**p['env'], 'RUN_ID': run_id, 'RUN_INPUTS': f'{VOLUME_MOUNT}/{run_id}/inputs',
                   'MRUN_REPO': REMOTE_REPO, 'MRUN_PYTHON': 'python',
                   'PYTHONPATH': ':'.join([f'{REMOTE_REPO}/{x}' for x in p['pythonpath']]
                                          + [x for x in p['env'].get('PYTHONPATH', '').split(':') if x]
                                          + [f'{REMOTE_REPO}/{SCAFFOLD}'])}
            self.attempt = Attempt(f'{VOLUME_MOUNT}/{run_id}/{task["name"]}',
                                   p['argv'] + list(task.get('args', [])), p['cwd'], env,
                                   budget_s=p['budget_s'], grace_s=p['grace_s'], commit=vol.commit,
                                   commit_every_s=p['commit_every_s'],
                                   retry_on_failure=p['retry_on_failure'],
                                   interrupt_after_s=task.get('interrupt_after_s'))
            return {'task': task['name'], **self.attempt.run()}

        @modal.exit()
        def stop(self):
            if self.attempt is not None:
                self.attempt.shutdown('container_exit')

    return app, Runner
