"""Launch, watch, fetch and cancel GPU jobs on Modal; or run the same job locally.

    mrun jobs                                   list job files
    mrun launch JOB [--gpu H100] [--input F]... [--args "..."] [--tasks tasks.json]
    mrun status [RUN_ID]                        state of every task (latest run by default)
    mrun logs RUN_ID [--task NAME] [-n 40]      tail of the solver logs on the Volume (every task by default)
    mrun get RUN_ID [--wait] [--to DIR]         download the run folder (default .compute/modal/RUN_ID)
    mrun cancel RUN_ID                          stop the app; checkpoints stay on the Volume
    mrun resume RUN_ID [--gpu B200] [--force]   relaunch unfinished tasks; refuses while one is still running
    mrun local JOB [--python P] [--interrupt-after S] [--run-id ID] ...   same contract, no Modal

A tasks file is a JSON list of {"name": ..., "args": [...]} for fan-out over independent solves.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spec import GPUS, PLACEHOLDERS, REPO, VOLUME, list_jobs, load_job  # noqa: E402

RUNS = REPO / '.compute' / 'modal'          # ignored by git
RECORDS = RUNS / 'runs'


# ---------------------------------------------------------------- helpers

def load_env():
    """Modal tokens from the repository .env when not already in the environment."""
    f = REPO / '.env'
    if f.exists():
        for line in f.read_text().splitlines():
            k, _, v = line.partition('=')
            if k.strip().startswith('MODAL_') and v:
                os.environ.setdefault(k.strip(), v.strip().strip('"\''))


def git_state():
    def g(*a):
        return subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=g('rev-parse', 'HEAD'), dirty=bool(g('status', '--porcelain', '--untracked-files=no')))


def file_hashes(job):
    out = {}
    for rel in job.include:
        p = REPO / rel
        files = [p] if p.is_file() else [f for f in p.rglob('*.py') if '__pycache__' not in f.parts]
        for f in sorted(files):
            out[str(f.relative_to(REPO))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def parse_gpu(s):
    if s is None or s.lower() in ('none', 'cpu'):
        return None
    gpus = [g.strip() for g in s.split(',')]
    for g in gpus:
        if g.split(':')[0].rstrip('!') not in GPUS:
            print(f'warning: {g} is not in the known list {GPUS}', file=sys.stderr)
    return gpus if len(gpus) > 1 else gpus[0]


def make_tasks(a, job):
    if a.tasks:
        tasks = json.loads(Path(a.tasks).read_text())
    else:
        tasks = [dict(name='main', args=[])]
    extra = shlex.split(a.args or '')
    for t in tasks:
        t['args'] = list(t.get('args', [])) + extra or list(job.default_args)
        if a.interrupt_after:
            t['interrupt_after_s'] = a.interrupt_after
    names = [t['name'] for t in tasks]
    assert len(set(names)) == len(names), 'task names must be unique'
    return tasks


def new_run_id(job):
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return f'{job.name}-{ts}-{uuid.uuid4().hex[:4]}'


def record(run_id):
    if run_id is None:
        recs = sorted(RECORDS.glob('*.json'), key=lambda p: p.stat().st_mtime)
        if not recs:
            raise SystemExit('no runs recorded')
        return json.loads(recs[-1].read_text())
    return json.loads((RECORDS / f'{run_id}.json').read_text())


def vol_read(vol, path):
    try:
        return b''.join(vol.read_file(path))
    except Exception:
        return None


# ---------------------------------------------------------------- commands

def cmd_jobs(a):
    for name in list_jobs():
        j = load_job(name)
        print(f'{j.name:12s} gpu={j.gpu!s:12s} budget={j.budget_hours}h  {j.notes}')
    print('\nGPUs:', ', '.join(GPUS), '\nCommand placeholders:\n' + PLACEHOLDERS)


def _spawn(job, gpu, run_id, tasks, rec):
    import modal
    from remote import build
    app, Runner = build(job, gpu)
    with modal.enable_output(), app.run(detach=True):
        runner = Runner()
        calls = {t['name']: runner.run.spawn(run_id, t).object_id for t in tasks}
        rec.update(app_id=app.app_id, gpu=gpu, calls={**rec.get('calls', {}), **calls})
    RECORDS.mkdir(parents=True, exist_ok=True)
    (RECORDS / f'{run_id}.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(json.dumps(dict(run_id=run_id, app_id=rec['app_id'], gpu=gpu, tasks=list(calls)), indent=2))
    print(f'\nWatch: mrun status {run_id}   Logs: mrun logs {run_id}   Fetch: mrun get {run_id} --wait')


def cmd_launch(a):
    import modal
    job = load_job(a.job)
    gpu = parse_gpu(a.gpu) if a.gpu else job.gpu
    for k in ('budget_hours', 'retries'):
        if getattr(a, k) is not None:
            setattr(job, k, getattr(a, k))
    run_id = a.run_id or new_run_id(job)
    tasks = make_tasks(a, job)
    vol = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
    if a.input:
        with vol.batch_upload(force=True) as up:
            for f in a.input:
                up.put_file(f, f'/{run_id}/inputs/{Path(f).name}')
    rec = dict(run_id=run_id, job=a.job, created_unix=time.time(), volume=VOLUME, tasks=tasks,
               inputs=[str(Path(f).resolve()) for f in a.input], git=git_state(),
               source_sha256=file_hashes(job), budget_hours=job.budget_hours)
    _spawn(job, gpu, run_id, tasks, rec)


def call_running(cid) -> bool:
    import modal
    if cid is None:
        return False
    try:
        modal.FunctionCall.from_id(cid).get(timeout=0)
    except TimeoutError:
        return True
    except Exception:
        pass
    return False


def task_states(rec, vol):
    import modal
    rows = []
    for t in rec['tasks']:
        name, cid = t['name'], rec['calls'].get(t['name'])
        res, call_state = None, 'unknown'
        try:
            res = modal.FunctionCall.from_id(cid).get(timeout=0)
            call_state = res.get('state', 'returned')
        except TimeoutError:
            call_state = 'running'
        except Exception as e:
            call_state = f'error: {type(e).__name__}: {str(e)[:120]}'
        run = vol_read(vol, f'/{rec["run_id"]}/{name}/run.json')
        att = json.loads(run)['attempts'] if run else []
        rows.append(dict(task=name, call=call_state, attempts=len(att),
                         last=att[-1]['state'] if att else '-',
                         gpu=(att[-1]['gpu'] or {}).get('name') if att else '-',
                         done=vol_read(vol, f'/{rec["run_id"]}/{name}/DONE.json') is not None, result=res))
    return rows


def cmd_status(a):
    import modal
    rec = record(a.run_id)
    vol = modal.Volume.from_name(VOLUME)
    age = (time.time() - rec['created_unix']) / 3600
    print(f'{rec["run_id"]}  job={rec["job"]}  gpu={rec["gpu"]}  app={rec["app_id"]}  age={age:.2f} h')
    for r in task_states(rec, vol):
        print(f'  {r["task"]:16s} call={r["call"]:18s} attempts={r["attempts"]} last={r["last"]:14s} '
              f'gpu={r["gpu"]}  done={r["done"]}')
        if r['result'] and r['result'].get('state') == 'failed':
            print('    ' + r['result'].get('log_tail', '')[-600:].replace('\n', '\n    '))


def cmd_logs(a):
    import modal
    rec = record(a.run_id)
    vol = modal.Volume.from_name(VOLUME)
    for task in [a.task] if a.task else [t['name'] for t in rec['tasks']]:
        base = f'/{rec["run_id"]}/{task}/logs'
        try:
            logs = sorted(e.path for e in vol.listdir(base))
        except Exception:
            print(f'== {base}: no logs yet (not started or not committed yet)')
            continue
        for p in logs[-1:] if not a.all else logs:
            text = (vol_read(vol, p) or b'').decode(errors='replace').splitlines()
            print(f'== {p}')
            print('\n'.join(text[-a.n:]))


def cmd_get(a):
    import modal
    rec = record(a.run_id)
    if a.wait:
        for name, cid in rec['calls'].items():
            while True:
                try:
                    r = modal.FunctionCall.from_id(cid).get(timeout=60)
                    print(name, json.dumps({k: v for k, v in r.items() if k != 'log_tail'}))
                    break
                except TimeoutError:
                    continue
                except Exception as e:   # transient client disconnects; the call keeps running
                    if any(s in repr(e) for s in ('StreamTerminated', 'UNAVAILABLE', 'Connection')):
                        time.sleep(5)
                        continue
                    print(name, 'error:', repr(e))
                    break
    dest = Path(a.to) if a.to else RUNS / rec['run_id']
    tmp = dest.parent / f'.download-{rec["run_id"]}'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    subprocess.run([sys.executable, '-m', 'modal', 'volume', 'get', VOLUME, f'/{rec["run_id"]}', str(tmp)], check=True)
    shutil.rmtree(dest, ignore_errors=True)
    (tmp / rec['run_id']).rename(dest)
    tmp.rmdir()
    shutil.copy(RECORDS / f'{rec["run_id"]}.json', dest / 'request.json')
    print(f'downloaded to {dest}')


def cmd_cancel(a):
    rec = record(a.run_id)
    subprocess.run([sys.executable, '-m', 'modal', 'app', 'stop', '--yes', rec['app_id']], check=False)
    print('stopped; checkpoints remain on the Volume. Relaunch with: mrun resume', rec['run_id'])


def cmd_resume(a):
    import modal
    rec = record(a.run_id)
    job = load_job(rec['job'])
    vol = modal.Volume.from_name(VOLUME)
    todo = [t for t in rec['tasks'] if vol_read(vol, f'/{rec["run_id"]}/{t["name"]}/DONE.json') is None]
    if not todo:
        return print('all tasks done')
    running = [t['name'] for t in todo if call_running(rec['calls'].get(t['name']))]
    if running and not a.force:
        raise SystemExit(f'still running: {running}. A second container would write to the same folder; '
                         'wait until `mrun status` no longer shows them running, or pass --force.')
    for t in todo:
        t.pop('interrupt_after_s', None)
    if a.budget_hours is not None:
        job.budget_hours = a.budget_hours
    print('resuming', [t['name'] for t in todo])
    _spawn(job, parse_gpu(a.gpu) if a.gpu else rec['gpu'], rec['run_id'], todo, rec)


def cmd_local(a):
    import signal
    from worker import Attempt, Retry

    def on_term(signum, frame):   # behave like a preempted container: stop the solver gracefully
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    job = load_job(a.job)
    run_id = a.run_id or new_run_id(job)
    base = RUNS / 'local' / run_id
    inputs = base / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    for f in a.input:
        shutil.copy(f, inputs / Path(f).name)
    python = a.python or sys.executable
    argv = [x.replace('{PYTHON}', python) for x in job.command]
    rc = 0
    for t in make_tasks(a, job):
        env = {**job.env, 'RUN_ID': run_id, 'RUN_INPUTS': str(inputs), 'MRUN_REPO': str(REPO),
               'MRUN_PYTHON': python,
               'PYTHONPATH': os.pathsep.join([str(REPO / x) for x in job.pythonpath]
                                         + [x for x in job.env.get('PYTHONPATH', '').split(os.pathsep) if x]
                                         + [str(HERE)])}
        att = Attempt(base / t['name'], argv + t['args'], str(REPO / job.cwd), env,
                      budget_s=(a.budget_hours or job.budget_hours) * 3600, grace_s=job.grace_s,
                      commit_every_s=job.commit_every_s, retry_on_failure=job.retry_on_failure,
                      interrupt_after_s=t.get('interrupt_after_s'))
        try:
            res = att.run()
        except Retry as e:
            res, rc = dict(state='interrupted', note=str(e)), EXIT_RETRY_LOCAL
        print(json.dumps({'task': t['name'], **{k: v for k, v in res.items() if k != 'log_tail'}}))
        if res.get('state') == 'failed':
            print(res.get('log_tail', ''))
            rc = 1
    print(f'run dir: {base}   (rerun with --run-id {run_id} to resume)')
    sys.exit(rc)


EXIT_RETRY_LOCAL = 75


def main():
    load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('jobs')

    def common(p):
        p.add_argument('job')
        p.add_argument('--input', action='append', default=[], help='file copied to {INPUTS}')
        p.add_argument('--args', help='extra solver arguments, appended to every task')
        p.add_argument('--tasks', help='JSON list of {"name", "args"} for fan-out')
        p.add_argument('--run-id')
        p.add_argument('--budget-hours', type=float)
        p.add_argument('--interrupt-after', type=float, help='test: SIGTERM the solver once after S seconds')

    p = sub.add_parser('launch')
    common(p)
    p.add_argument('--gpu', help='e.g. H100, A100-80GB, B200, "H100,A100-80GB" (fallback), H100:2, none')
    p.add_argument('--retries', type=int)
    p = sub.add_parser('local')
    common(p)
    p.add_argument('--python', help='interpreter for the solver (default: this one)')
    for name in ('status', 'cancel'):
        sub.add_parser(name).add_argument('run_id', nargs='?' if name == 'status' else None)
    p = sub.add_parser('logs')
    p.add_argument('run_id')
    p.add_argument('--task', help='one task (default: every task of the run)')
    p.add_argument('-n', type=int, default=40)
    p.add_argument('--all', action='store_true')
    p = sub.add_parser('get')
    p.add_argument('run_id')
    p.add_argument('--wait', action='store_true')
    p.add_argument('--to')
    p = sub.add_parser('resume')
    p.add_argument('run_id')
    p.add_argument('--gpu')
    p.add_argument('--force', action='store_true', help='relaunch even if a call still looks running')
    p.add_argument('--budget-hours', type=float)
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
