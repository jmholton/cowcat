# CLAUDE.md - cowcat

Guidance for Claude Code (or any assistant) working in a clone of this repository.

## What this is

A research codebase that trains a 3D U-Net (with a parallel Fourier Neural Operator branch)
to reconstruct true electron density from phased crystallographic maps that carry model
error, currently the error from unmodelled alternate conformations. Inputs are four map
channels from a refined partial model (2Fo-Fc, Fo-Fc, Fc, and a "ch3" deconvolution
channel); the target is `truth - Fc`. Training data are synthetic: random or jiggled
proteins with multi-conformer "truth" structures, refined with refmac against their own
computed data. A real dataset (PDB 1aho) is used as an out-of-domain R-free check.

`README.md` describes the architecture and the train/pack/infer commands. It is a working
research repo: many scripts are experiments, and results tables in the README are a snapshot.

## Layout (flat)

- Data generation (write `sample_NNNNN/` dirs with `2fofc.map fofc.map fc.map truth.map
  metadata.json`, often `refmacout.mtz`):
  `generate_protein.py` (main pipeline), `generate_simple.py` (a few O atoms, one missing; fast),
  `generate_1aho.py` (jiggled 1aho), `generate_data.py` (oldest, kept for reference).
- `pack.py` - packs sample dirs into memory-mapped `X.npy (N,4,D,H,W)`, `Y.npy`, `S.npy`.
- `model.py` (UNet3D + FNO), `dataset.py`, `train.py` (single GPU or DDP via torchrun),
  `eval_1aho.py` (per-epoch R-free on a real-data directory, called by train.py).
- `infer.py` (one map triple -> predicted difference map plus `predicted.map` = pred + Fc),
  `rfactor.py` (k+B scaling and R/R-free of a predicted map against an MTZ),
  `infer_multisample.py`, `infer_dataset.py`, `eval_*.py`.
- Net2 (per-voxel uncertainty): `pack_with_pred.py`, `train_sigma.py`.
- Conformer/model-building experiments on 1aho: `explore_1aho_fusion.py`, `rebuild_iterate.py`,
  `swapscan_varconf.py`, `condense_*.py`, `run_untangler_1aho.py`.
- Helpers: `build_n2c.awk`, `build_c2n.awk`, `build_side.awk`, `jigglepdb.awk` and other
  `.awk` PDB tools; `refmac_occupancy_setup.com`, `converge_refmac.com` (tcsh).
- Wrappers: `train.csh`, `pack.csh`, `infer.csh`, `generate.csh`, `train.sh`,
  `slurm_untangler_1aho.sh`, `_test_pytorch.sh`. Site settings and job launch:
  `cowcat_site.sh` (shell), `cowcat_site.py` (Python), `cluster.sh` (sourced), knobs in
  `settings.template` (see below).

## Dependencies

Two Python environments are needed and must not be mixed up:
- **CCP4's Python (`ccp4-python`)** for data generation and anything importing `gemmi`
  (gemmi ships with CCP4). Source CCP4's `ccp4.setup-sh`/`ccp4.setup-csh` first; scripts expect
  `refmac5`, `uniqueify`, `cavenv` and friends on `PATH` and use `$CCP4_SCR` (default `/tmp`).
- **A Python with PyTorch** (README: >= 2.3, CUDA GPU for training) plus numpy/scipy for
  `train.py`, `pack.py`, `dataset.py`, `infer.py`, `model.py`. `rfactor.py` and `eval_1aho.py`
  also need gemmi; `eval_1aho.py` shells out to `ccp4-python` for its MTZ read, so that must
  be on `PATH` too (if it is not, training continues without the R-free column).
  Any environment with both torch and gemmi works for everything.
- **Phenix** for `generate_protein.py` (`phenix.geometry_minimization`, `phenix.reduce`), found
  via `shutil.which`.
- Tool lookup: a `COWCAT_*` setting if there is one, then `shutil.which()`, then absolute
  `/programs/...` paths (SBGrid layout). `reoccupy.awk` (`COWCAT_REOCCUPY`),
  `molprobify_runme.com` (`COWCAT_MOLPROBIFY`) and `add_waters.com` (called by
  `generate_protein.py`'s optional water-fill rounds) are not in this repo; they are in the
  author's `bespoke_amber_restraints` repository. Without them the condensation scripts stop
  with a message, swapscan skips wE, and water-fill is skipped.

Nothing compiles.

## Running without a cluster

The Python scripts run locally; SLURM is optional.
- Generate locally: `ccp4-python generate_simple.py --outdir data/test_simple --nsamples 10`
  (or `generate_protein.py ... --workers N`). `--submit` instead writes a SLURM array script
  (`--partition`, `--account`, `--qos`, `--max-array`) and submits it if `sbatch` is on
  `PATH`, else runs its tasks locally (`cowcat_site.submit`); `--sample-id K` (`--task K` in
  `generate_simple.py`) runs one sample and is what each array task calls. Partition,
  account and QOS default to `COWCAT_PARTITION_CPU`/`COWCAT_ACCOUNT`/`COWCAT_QOS_CPU`
  (environment or `settings.local`), else are left to Slurm.
- Pack: `python pack.py --data DIR --softsign --workers 8` (writes `DIR_softsign/` unless
  `--outdir`).
- Train: `python train.py --data DIR_softsign [DIR2 ...] --outdir checkpoints_x --epochs 200`;
  multi-GPU: `torchrun --nproc_per_node=N train.py ...`. Add `--eval-1aho-dir DIR` only if you
  have a real-data directory (2fofc/fofc/fc maps + `refmacout_minRfree.mtz`); the `1aho*/`
  data directories are git-ignored and not distributed.
- Infer: `python infer.py --checkpoint best.pt --2fofc 2fofc.map --fofc fofc.map --fc fc.map --softsign`.
- Score: `python rfactor.py --mtz refmacout.mtz --fc fc.map --pred predicted.map [--fo-label FP]`.

The tcsh wrappers go through `cowcat_site.sh run cpu|gpu|refmac`: Slurm (`sbatch --wrap`,
or `srun` for infer.csh) when present, otherwise the command runs in the foreground.
PyTorch comes from `cowcat_site.sh python` (active Python with torch, then
`/programs/pytorch`, or `COWCAT_PYTHON`). Site options live in `settings.local`
(git-ignored; copy `settings.template`); `./cowcat_site.sh info` shows what is in force.
`generate.csh <outdir> [nsamples]` runs one fixed recipe (the "boiled" 1aho set).

## Tests

There is no test suite. `_test_pytorch.sh` only checks that torch loads and sees a GPU.
A minimal end-to-end check: generate ~10 `generate_simple.py` samples locally, pack them,
train a couple of epochs, and run `infer.py` on one sample.

## Conventions and gotchas

- **The ch3 encoding must match** across `pack.py`, `train.py`, `infer.py` and `eval_1aho.py`
  (`--softsign`, `--mobius`, `--crossp-unitratio`, `--crossp-raw`, or default signed-sqrt).
  Packed directories carry the encoding as a suffix (`*_softsign`, ...). In all cases
  `ratio = FFT(Fo-Fc)/FFT(Fc)`.
- **`rfactor.py --pred` wants the total map** (`predicted.map` = pred + Fc), not the
  difference map. Passing the difference gives nonsense (k ~ 6, R ~ 0.5). A failed
  `infer.py` can leave a stale `predicted.map` from an earlier checkpoint; check exit status.
- **MTZ labels**: real-data MTZs here use `FP`, not `F`; pass `--fo-label FP` or get zero
  matched reflections and an IndexError.
- **CCP4 map axis order**: numpy loads maps as (NS, NR, NC) = (Z, Y, X); index Fourier
  coefficients as `ft[L % nz, K % ny, H % nx]`, never `ft[H, K, L]`.
- **Maps are the full unit cell**, not the ASU (gemmi `transform_f_phi_to_map`): in P212121 the
  network sees 4 copies, and the global map maximum may sit on a symmetry mate. Sample at atom
  positions instead of searching from the global peak. Read the grid from the map header;
  gemmi rounds to FFT-friendly sizes. `_load_map` takes the data offset as
  `filesize - 4*n`, so header size (1024 + symmetry records) does not matter.
- **`pack.py` zero-fills failed samples** without raising. After packing check
  `(np.abs(X).reshape(N,-1).max(1) == 0).sum()`, and never pack while generation is running.
- **DDP needs `find_unused_parameters=True`** (the `scale_head` gets no gradient under MSE).
  Two torchrun jobs on one node collide on port 29500: pass `--master-port`.
- `--pretrain` loads with `strict=False` by default (mismatched keys dropped silently);
  `--pretrain-strict` to refuse. Checkpoints from the BatchNorm era need `--bn`.
- `best.pt`'s stored `best_val` lags by one update; trust the log line.
- Batch size 1 with heteroscedastic NLL collapses to overconfidence; use `--accum-steps`.
  `pin_memory` is disabled for multi-GPU DataParallel (non-torchrun) runs to avoid a
  DataLoader hang.
- **refmac runs in a temp dir** (`cwd=`): pass absolute paths for XYZIN/HKLIN.
- `cavenv` SYMM needs the space-group number, not the H-M symbol.
- **Strip SCALE records whenever CRYST1 changes** (phenix geometry minimisation writes SCALE for
  its own box; stale SCALE lines put atoms in the wrong cell).
- Generation flags: `--vary-flood` does nothing unless `--n-flood` > 0, and then ignores
  `--flood-occ`; `--flood-avoid-fullocc` is accepted but unused.
- Keep at most ~1000 samples per data directory (filesystem metadata cost on cluster disks).
- On NFS, `shutil.rmtree` can fail with ENOTEMPTY; the code uses `rm -rf` via subprocess.
- `.gitignore` excludes `data*/`, `checkpoints*/`, `1aho*/`, all `.map/.mtz/.pdb` and `.npy`
  arrays: data and models are never committed.
