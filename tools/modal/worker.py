"""Preemption-tolerant attempt controller. Plain Python: runs inside a Modal container or locally.

One task = one folder (RUN_DIR) that survives preemption. Each attempt:
  1. returns at once if RUN_DIR/DONE.json exists (a replayed input is a no-op);
  2. stops if the task's wall-clock budget, counted from its first attempt, is spent;
  3. starts the solver as a child in its own process group, logging to RUN_DIR/logs/;
  4. commits the Volume every `commit_every_s` so checkpoints are durable before any kill;
  5. on shutdown (preemption, cancel, budget) sends SIGTERM, waits `grace_s`, then SIGKILL,
     records the attempt and commits once more.
Exit codes: 0 done (DONE.json), 75 interrupted and safe to retry, anything else failed (FAILED.json).
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

EXIT_RETRY = 75


class Retry(RuntimeError):
    """Raised so the platform reruns the same input; the solver resumes from RUN_DIR."""


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def gpu_info() -> dict:
    for smi_bin in ('nvidia-smi', '/usr/lib/wsl/lib/nvidia-smi'):
        try:
            out = subprocess.run([smi_bin, '--query-gpu=name,memory.total,driver_version',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                 timeout=30, check=True).stdout.strip().splitlines()
            name, mem, drv = [s.strip() for s in out[0].split(',')]
            return dict(name=name, count=len(out), mem_gib=int(float(mem) / 1024), driver=drv)
        except Exception:
            pass
    return dict(name=None, count=0, mem_gib=0, driver=None)


class Attempt:
    def __init__(self, run_dir, argv, cwd, env=None, budget_s=12 * 3600, grace_s=20.0,
                 commit=lambda: None, commit_every_s=60.0, retry_on_failure=False,
                 interrupt_after_s=None, log=lambda m: print(m, flush=True)):
        self.run_dir = Path(run_dir)
        self.argv, self.cwd, self.env = list(argv), cwd, dict(env or {})
        self.budget_s, self.grace_s = budget_s, grace_s
        self._commit, self.commit_every_s = commit, commit_every_s
        self.retry_on_failure = retry_on_failure
        self.interrupt_after_s = interrupt_after_s   # test hook: SIGTERM the child once
        self.log = log
        self.proc = None
        self.record = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._closed = False

    # ------------------------------------------------------------------ helpers
    def commit(self):
        with self._lock:
            try:
                self._commit()
            except Exception as e:   # a failed periodic commit must not kill the run
                self.log(f'[worker] commit failed: {e!r}')

    def _state(self):
        f = self.run_dir / 'run.json'
        return json.loads(f.read_text()) if f.exists() else dict(created_unix=time.time(), attempts=[])

    def _save_attempt(self, **kw):
        st = self._state()
        self.record.update(kw)
        st['attempts'] = [a for a in st['attempts'] if a['n'] != self.record['n']] + [self.record]
        dump(self.run_dir / 'run.json', st)

    def _subst(self, s, ctx):
        for k, v in ctx.items():
            s = s.replace('{' + k + '}', str(v))
        return s

    # ------------------------------------------------------------------ main
    def run(self) -> dict:
        done = self.run_dir / 'DONE.json'
        if done.exists():
            return {**json.loads(done.read_text()), 'replayed': True}
        self.run_dir.mkdir(parents=True, exist_ok=True)
        st = self._state()
        used = time.time() - st['created_unix']
        if used >= self.budget_s:
            out = dict(state='budget_exhausted', used_s=used, budget_s=self.budget_s)
            dump(self.run_dir / 'FAILED.json', out)
            self.commit()
            return out
        (self.run_dir / 'FAILED.json').unlink(missing_ok=True)   # a relaunch retries a failed task
        n = 1 + max([a['n'] for a in st['attempts']], default=0)
        gpu = gpu_info()
        ctx = dict(RUN_DIR=self.run_dir, TASK=self.run_dir.name, INPUTS=self.env.get('RUN_INPUTS', ''), ATTEMPT=n,
                   REPO=self.env.get('MRUN_REPO', ''), PYTHON=self.env.get('MRUN_PYTHON', 'python'),
                   GPU_MEM_GIB=gpu['mem_gib'], GPU_POOL_GIB=int(0.85 * gpu['mem_gib']))
        argv = [self._subst(a, ctx) for a in self.argv]
        self.record = dict(n=n, start_unix=time.time(), host=socket.gethostname(), gpu=gpu,
                           argv=argv, state='running')
        dump(self.run_dir / 'run.json', st)
        self._save_attempt()
        self.commit()
        logf = self.run_dir / 'logs' / f'attempt-{n:03d}.log'
        logf.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **self.env, 'RUN_DIR': str(self.run_dir), 'RUN_ATTEMPT': str(n),
               'MRUN_GPU_MEM_GIB': str(gpu['mem_gib'])}
        self.log(f'[worker] attempt {n} on {gpu["name"]}: {" ".join(argv)}')
        remaining = self.budget_s - used
        try:
            with open(logf, 'ab') as lf:
                self.proc = subprocess.Popen(argv, cwd=self.cwd, env=env, stdout=lf,
                                             stderr=subprocess.STDOUT, start_new_session=True)
            threading.Thread(target=self._pump, daemon=True).start()
            if self.interrupt_after_s and n == 1:
                timer = threading.Timer(self.interrupt_after_s, self._signal_child)
                timer.daemon = True
                timer.start()
            try:
                rc = self.proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                self.shutdown('budget_exhausted')
                out = dict(state='budget_exhausted', budget_s=self.budget_s, attempt=n)
                dump(self.run_dir / 'FAILED.json', out)
                self.commit()
                return out
            return self._finish(rc, logf)
        finally:
            self.shutdown('interrupted')   # no-op after a normal finish

    def _finish(self, rc, logf):
        self._closed = True
        self._stop.set()
        elapsed = time.time() - self.record['start_unix']
        if rc == 0:
            self._save_attempt(state='done', returncode=0, end_unix=time.time())
            out = dict(state='done', attempts=self.record['n'], last_attempt_s=elapsed,
                       gpu=self.record['gpu']['name'])
            dump(self.run_dir / 'DONE.json', out)
            self.commit()
            return out
        tail = logf.read_text(errors='replace')[-4000:]
        if rc == EXIT_RETRY or self.retry_on_failure:
            self._save_attempt(state='interrupted', returncode=rc, end_unix=time.time())
            self.commit()
            raise Retry(f'attempt {self.record["n"]} exited {rc}; resume from {self.run_dir}')
        self._save_attempt(state='failed', returncode=rc, end_unix=time.time())
        out = dict(state='failed', returncode=rc, attempt=self.record['n'], log_tail=tail)
        dump(self.run_dir / 'FAILED.json', out)
        self.commit()
        return out

    def _pump(self):
        while not self._stop.wait(self.commit_every_s):
            self.commit()

    def _signal_child(self, sig=signal.SIGTERM):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                pass

    def shutdown(self, reason='interrupted'):
        """Idempotent. Called from `finally`, from Modal's @exit hook and on budget expiry."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self.proc is not None and self.proc.poll() is None:
            self.log(f'[worker] {reason}: SIGTERM to solver, {self.grace_s:.0f} s to checkpoint')
            self._signal_child(signal.SIGTERM)
            try:
                self.proc.wait(timeout=self.grace_s)
            except subprocess.TimeoutExpired:
                self._signal_child(signal.SIGKILL)
                self.proc.wait()
        if self.record is not None:
            rc = self.proc.returncode if self.proc else None
            self._save_attempt(state=reason, returncode=rc, end_unix=time.time())
        self.commit()
