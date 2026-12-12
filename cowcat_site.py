"""Site settings for cowcat's Python scripts.

Every setting is looked up in this order, and the last step never fails:

  1. the script's own command-line flag (handled by the script)
  2. an environment variable, e.g. COWCAT_PARTITION_CPU
  3. settings.local next to this file (or the file named by $COWCAT_SETTINGS),
     sourced with /bin/sh; see settings.template for the knobs
  4. detection: `sbatch` on PATH means Slurm is available
  5. built-in default: no cluster, run locally on all cores; programs from PATH

cluster.sh does the same for the shell wrappers.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
_file_settings = None


def _load_settings_file():
    """Return the COWCAT_* values set by settings.local ({} if there is none)."""
    global _file_settings
    if _file_settings is not None:
        return _file_settings
    _file_settings = {}
    path = os.environ.get('COWCAT_SETTINGS') or str(SCRIPT_DIR / 'settings.local')
    if not os.path.isfile(path):
        return _file_settings
    dump = 'import json, os; print(json.dumps(dict(os.environ)))'
    try:
        r = subprocess.run(
            ['sh', '-c', 'set -a; . "$1" >/dev/null 2>&1; exec "$2" -c "$3"',
             'sh', path, sys.executable, dump],
            capture_output=True, text=True, timeout=60)
        env = json.loads(r.stdout or '{}')
        _file_settings = {k: v for k, v in env.items() if k.startswith('COWCAT_')}
    except Exception as e:                       # never fatal
        print(f'cowcat: could not read {path} ({e}); using defaults',
              file=sys.stderr)
    return _file_settings


def setting(name, default=None):
    """Environment variable, then settings.local, then `default`."""
    v = os.environ.get(name)
    if not v:
        v = _load_settings_file().get(name)
    return v if v else default


def ncpu():
    try:
        return max(1, int(setting('COWCAT_NCPU') or 0) or os.cpu_count() or 1)
    except ValueError:
        return os.cpu_count() or 1


def use_slurm():
    """True if jobs should go to Slurm (COWCAT_CLUSTER=auto|slurm|local)."""
    mode = (setting('COWCAT_CLUSTER', 'auto') or 'auto').lower()
    if mode in ('local', 'none', 'no', '0'):
        return False
    have = shutil.which('sbatch') is not None
    if mode == 'slurm' and not have:
        print('cowcat: COWCAT_CLUSTER=slurm but sbatch is not on PATH; '
              'running locally', file=sys.stderr)
    return have


def find_program(name, setting_name=None, fallbacks=()):
    """Setting (a full path), then PATH, then the given fallback paths. None if absent."""
    if setting_name:
        v = setting(setting_name)
        if v:
            return v
    p = shutil.which(name)
    if p:
        return p
    for f in fallbacks:
        if os.path.isfile(f) and os.access(f, os.X_OK):
            return str(f)
    return None


def refmac5_newhess(fallback):
    """refmac5-newhess for the condensation scripts: setting, PATH, the SBGrid
    CCP4 8.0 path, else `fallback` (the plain refmac5) with a one-line note."""
    p = find_program('refmac5-newhess', 'COWCAT_REFMAC5_NEWHESS',
                     ['/programs/ccp4-8.0/bin/refmac5-newhess'])
    if p:
        return Path(p)
    print(f'cowcat: refmac5-newhess not found (COWCAT_REFMAC5_NEWHESS); '
          f'using {fallback}', file=sys.stderr)
    return Path(fallback)


def require_program(name, setting_name=None, fallbacks=(), why=''):
    """Like find_program, but exit with a one-line message naming the program."""
    p = find_program(name, setting_name, fallbacks)
    if p is None:
        hint = f' or set {setting_name}' if setting_name else ''
        sys.exit(f'cowcat: {name} not found: put it on PATH{hint}'
                 + (f' ({why})' if why else ''))
    return p


# ── Submitting jobs ───────────────────────────────────────────────────────────

def _sbatch_options(script, extra_args):
    opts = {}
    toks = []
    with open(script) as f:
        for line in f:
            if line.startswith('#SBATCH'):
                toks += shlex.split(line[len('#SBATCH'):])
    for tok in toks + list(extra_args):
        if tok.startswith('--') and '=' in tok:
            k, v = tok[2:].split('=', 1)
            opts[k] = v
    return opts


def _array_indices(spec):
    if not spec:
        return [None], 0
    spec, _, limit = spec.partition('%')
    out = []
    for part in spec.split(','):
        m = re.fullmatch(r'(\d+)(?:-(\d+)(?::(\d+))?)?', part.strip())
        if not m:
            continue
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        step = int(m.group(3)) if m.group(3) else 1
        out += list(range(a, b + 1, step))
    return out, int(limit) if limit.isdigit() else 0


def _run_local(script, extra_args):
    opts = _sbatch_options(script, extra_args)
    indices, limit = _array_indices(opts.get('array'))
    cpt = int(opts.get('cpus-per-task', '1') or 1)
    workers = max(1, ncpu() // max(cpt, 1))
    if limit:
        workers = min(workers, limit)
    workers = min(workers, max(1, len(indices)))
    name = opts.get('job-name', Path(script).stem)
    print(f'cowcat: no Slurm found, running {len(indices)} task(s) of {name} '
          f'locally, {workers} at a time on {ncpu()} cores', flush=True)

    def one(idx):
        env = dict(os.environ, SLURM_SUBMIT_DIR=os.getcwd(),
                   SLURM_CPUS_PER_TASK=str(cpt))
        if idx is not None:
            env['SLURM_ARRAY_TASK_ID'] = str(idx)
        out = opts.get('output')
        fh = None
        if out:
            path = (out.replace('%A', 'local').replace('%j', 'local')
                       .replace('%a', str(idx if idx is not None else 0))
                       .replace('%x', name))
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            fh = open(path, 'a')
        try:
            return subprocess.run(['bash', str(script)], env=env, stdout=fh,
                                  stderr=subprocess.STDOUT if fh else None
                                  ).returncode
        finally:
            if fh:
                fh.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rcs = list(pool.map(one, indices))
    nfail = sum(1 for rc in rcs if rc != 0)
    return subprocess.CompletedProcess(
        ['bash', str(script)], 1 if nfail else 0,
        stdout=f'ran {len(rcs)} task(s) locally, {nfail} failed', stderr='')


def submit(script, extra_args=()):
    """sbatch `script` if Slurm is available, otherwise run it here.

    Locally, each array index (from `#SBATCH --array=` or an `--array=` in
    extra_args) runs as `bash script` with SLURM_ARRAY_TASK_ID set, as many at
    once as the cores allow given `--cpus-per-task`; this call then blocks
    until all tasks finish.  Returns a CompletedProcess either way.
    """
    if use_slurm():
        return subprocess.run(['sbatch', *extra_args, str(script)],
                              capture_output=True, text=True)
    return _run_local(script, extra_args)
