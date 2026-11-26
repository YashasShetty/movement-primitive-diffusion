# Change log: make sofa_env importable in the `mpd` conda env

- **Date:** 2026-10-17
- **Why:** SOFA tasks (grasp_lift_touch, bimanual_tissue_manipulation, ...) failed with
  `ModuleNotFoundError: No module named 'sofa_env'`. That happened because SOFA and `sofa_env` were only installed in
  the pyenv virtualenv `sofa`, not in `mpd`.
- **No repo files changed.** The only change is new packages in the `mpd` environment.

## What was done

1. **Did not** `pip install -e sofa_env` into `mpd`. Its `setup.py` pins `pyglet==1.5.21` and `PyOpenGL==3.1.7`, which
   would have downgraded `mpd`'s `pyglet 2.1.2` / `PyOpenGL 3.1.0`. It also pulls in the Sphinx docs toolchain.
2. Installed only the missing **runtime** dependencies of `sofa_env` into `mpd`. Pip's dry run showed packages being
   added only, with nothing upgraded or downgraded (numpy stays at 1.26.4):
   ```bash
   ~/miniconda3/envs/mpd/bin/python -m pip install open3d numba numpy-stl inputs
   ```
   Pulled in: `open3d-0.20.0 numba-0.68.0 llvmlite-0.50.0 numpy-stl-4.1.0 inputs-0.5 python-utils-4.1.2 dash-4.4.1
   flask-3.1.3 blinker-1.9.0 itsdangerous-2.2.0 configargparse-1.8.0 janus-2.0.0 pexpect-4.9.0 ptyprocess-0.7.0
   retrying-1.4.2`
3. **Downgraded `pyglet` 2.1.2 → 1.5.21** (the version `sofa_env` pins). Evaluation crashed with
   `AttributeError: module 'pyglet' has no attribute 'canvas'` because `sofa_env`'s renderer uses the pyglet 1.x API.
   Nothing in `mpd` requires pyglet 2: `pyrender` needs >=1.4.10, `trimesh` prefers <2, and this repo doesn't
   import pyglet.
   ```bash
   ~/miniconda3/envs/mpd/bin/python -m pip install pyglet==1.5.21
   ```
   `PyOpenGL` was left at 3.1.0 because `pyrender` pins it there.
4. `sofa_env` and SOFA's Python bindings are found through environment variables that point at the existing SOFA
   install (`/home/yashas/Desktop/RL_RAS/sofa_env/SOFA`, SOFA v24.06, the same one the pyenv `sofa` env uses).

## How to run (each new terminal)

```bash
conda activate mpd
export SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
export HYDRA_FULL_ERROR=1
```

## How to revert

```bash
~/miniconda3/envs/mpd/bin/python -m pip uninstall -y open3d numba llvmlite numpy-stl inputs python-utils dash flask \
    blinker itsdangerous configargparse janus pexpect ptyprocess retrying
~/miniconda3/envs/mpd/bin/python -m pip install pyglet==2.1.2   # restore the original pyglet
unset SOFA_ROOT PYTHONPATH
```
Before uninstalling, check that nothing else you've installed since depends on these (`pip check` afterwards).

## Verification
Smoke test, exit code 0, with the env vars above set:
```bash
WANDB_MODE=disabled python scripts/train.py --config-name dummy +experiments/grasp_lift_touch=train_prodmp_transformer \
  wandb.entity=dummy wandb.project=dummy wandb.mode=offline epochs=1 num_trajectories_in_env=2 \
  workspace_config.num_parallel_envs=2 workspace_config.num_upload_successful_videos=0 workspace_config.num_upload_failed_videos=0
```
Training ran, SOFA evaluation ran and logged all metrics, and a video was written. This was also the first live run of
the tissue-force metrics (`change_logs/2026-10-16_tissue_force_metrics.md`): `mean_tissue_force=2.95e-10`,
`max_tissue_force=1.7e-8`. The forces are near zero because a model trained for 1 epoch never reaches the gallbladder
(`final_phase=0`).

## Known caveats
- `mpd` has `gymnasium 1.3.0`; `sofa_env` was developed against `0.29.1` (the version in the pyenv `sofa` env).
  If a SOFA env errors in `reset`/`step` signatures or spaces, this version gap is the first suspect.
