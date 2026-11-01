"""Run the frozen Colab experiment sequentially and mirror every complete case.

Requires initialize() to have passed in the persistent remote kernel and the
remote manifest to have been downloaded locally. Does not restart kernels,
change quantization, or replace existing records on failure.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
import fcntl

ROOT = Path(__file__).resolve().parents[1]
OUT = None
SESSION = None


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def download(remote, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix+'.download')
    subprocess.run(['colab','download','-s',SESSION,remote,str(temp)],check=True,timeout=180)
    return temp


def main():
    global OUT, SESSION
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--session',required=True)
    args=parser.parse_args()
    OUT, SESSION=args.output.resolve(),args.session
    if OUT.is_relative_to(ROOT/'results'):
        parser.error('Bundled results are read-only; choose a fresh runs/ directory')
    OUT.mkdir(parents=True,exist_ok=True)
    lock = (OUT/'.controller.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (OUT/'manifest.json').exists(), 'Preflight must pass before orchestration'
    assert json.loads((OUT/'validation.json').read_text())['passed'], 'Download passed preflight evidence first'
    jobs = [json.loads(s) for s in (OUT/'jobs.jsonl').read_text().splitlines()]
    (OUT/'records').mkdir(exist_ok=True)
    (OUT/'execution_logs').mkdir(exist_ok=True)
    saved = {p.stem for p in (OUT/'records').glob('*.json')}
    try:
        for job in jobs:
            rid = job['record_id']
            if rid in saved:
                old = json.loads((OUT/'records'/(rid+'.json')).read_text())
                assert all(old[k]==v for k,v in job.items())
                continue
            save(OUT/'status.json',dict(state='running',completed=len(saved),total=72,current=rid,
                 session=SESSION,pid=os.getpid(),updated_at=now()))
            started = time.perf_counter()
            # Any uncaught error stops the controller. Never blindly resubmit a
            # timed-out request while the kernel may still be running it.
            with (OUT/'execution_logs'/(rid+'.log')).open('w') as log:
                subprocess.run(['colab','exec','-s',SESSION,'--timeout','7200'],
                     input=f"assert next(j['record_id'] for j in JOBS if not (OUT/'records'/(j['record_id']+'.json')).exists()) == {rid!r}\nrun_one()\n",
                     text=True,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=7260)
            dest = OUT/'records'/(rid+'.json')
            tmp = download('/content/qwen16/records/'+rid+'.json',dest)
            record = json.loads(tmp.read_text())
            assert record['finished'] and all(record[k]==v for k,v in job.items()), rid
            tmp.replace(dest)
            saved.add(rid)
            with (OUT/'responses.jsonl').open('a') as f:
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
                f.flush();os.fsync(f.fileno())
            save(OUT/'status.json',dict(state='running',completed=len(saved),total=72,last_completed=rid,
                 session=SESSION,pid=os.getpid(),updated_at=now()))
            print(f"[{len(saved)}/72] {rid}: {record['generated_tokens']} tokens, generation {record['elapsed_seconds']:.1f}s, including transfer {time.perf_counter()-started:.1f}s",flush=True)
        assert len(saved)==72
        # Regenerate aggregate in frozen job order so a resumed controller cannot
        # create duplicate/missing aggregate rows.
        with (OUT/'responses.jsonl.tmp').open('w') as f:
            for job in jobs:
                record=json.loads((OUT/'records'/(job['record_id']+'.json')).read_text())
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
        (OUT/'responses.jsonl.tmp').replace(OUT/'responses.jsonl')
        subprocess.run(['colab','log','-s',SESSION,'-o',str(OUT/'colab_session.ipynb')],check=True,timeout=120)
        subprocess.run(['colab','stop','-s',SESSION],check=True,timeout=120)
        save(OUT/'status.json',dict(state='complete',completed=72,total=72,session_released=True,updated_at=now()))
        print('All 72 results mirrored locally; T4 released.',flush=True)
    except BaseException as exc:
        save(OUT/'status.json',dict(state='failed',phase='controller',completed=len(saved),total=72,
             error=repr(exc),session=SESSION,updated_at=now(),
             note='Remote kernel may still be running. Inspect before resubmitting; preserved results must not be replaced.'))
        raise


if __name__=='__main__':
    main()
