# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo"]
#
# [tool.marimo.runtime]
# on_cell_change = "lazy"
# ///
"""Hardware policies on MoLab: train, evaluate, and download the runs and the
results. BATCH 13 (default) is the reward-value study: even load (0.5, 1,
1.5, 2.5, 3.5, 5), speed and turn tracking (x0.5, 0.75, 1.25, 1.5, 2, 2.5) and
power (cost of transport 0.025, 0.05, 0.1, 0.15, 0.2, 0.3), each against a
shared base with start/stop phased in gradually (iterations 150-1100 of 1500)
and a positive standing reward; tasks go2osc_wide_s13_<setting>, 19 settings
x 5 seeds = 95 runs of ~13 min (about 21 GPU-hours): split them with NPARTS
notebooks, PART 0..NPARTS-1.
BATCH 12 is the start/stop study: four reward settings of
the wide study (baseline, even2.5, track2, even2.5_track2) exactly as trained
there, with only start/stop added (go2osc_config.STARTSTOP; tasks
go2osc_wide_<setting>_startstop), 3 seeds each, 2000 iterations, evaluated
(grid, pushes, start/stop) and uploaded to W&B. 12 runs, about 17 min each;
PART 0/1 split them over two notebooks.
BATCH 11 trains go2osc_track on the PR #19 code
(TRAIN_BRANCH tripedal_test: the staff code plus our four files, whose
go2osc_config.py lists all 54 observations directly), so each run's saved
snapshot shows the same 54-value list as the custom implementation; the
evaluation is skipped; instead each run is exported as a policy bundle
(the staff's scripts/export_go2_policy.py, logs/policies/go2osc_track_seed<k>/)
and the runs and bundles download as one zip. One seed (2), 2500 iterations.
BATCH 10 trains go2osc_track (go2osc_track_curriculum_100hz, the
recommended task) again for deployment: the staff's go2_deploy loads a policy
from logs/<task>/<run> through the run's saved gym/envs, which must declare
the task literally (runs before commit 79c929c don't), 3 seeds of 2500
iterations. BATCH 9 trains the 100 Hz curriculum tasks from scratch
(go2osc_{baseline,track,even}_curriculum_100hz: pushes ramp in over the first
500 iterations, start/stop over 800-1200, 95% torque clip, speed taper and a
joint-speed penalty above 85%; 2500 iterations). BATCH 8 trains
go2osc_baseline and tripedal_pronk in one stage (95% motor limits, 500 Hz
physics, 2000 iterations from scratch); BATCH 7 is the earlier two-stage
version described below.

Policies (go2osc_config.FOLLOWUP_BATCHES[7]), each fine-tuned from its
committed checkpoint at 95% of the actuator torque and speed limits with
500 Hz physics:
    deploy_robust_clip_ft2         from deploy_robust seed 2
    even2.5_deploy_track_clip_ft2  from even2.5_deploy_track seed 2 (candidate)

Evaluation: the grid, pushes and start/stop (friction 0.3 if RUN_FRICTION),
with a progress line per running run every minute.

With WANDB (default on) and the WANDB_API_KEY secret set, each run's training
curves, evaluation and run folder are uploaded to Weights & Biases
(scripts/wandb_upload.py, project WANDB_PROJECT).

Split over two notebooks with PART (BATCH 7/8 - 0: the first policy, 1: the
second; BATCH 9 - 0 and 1 take alternate runs of the queue, 8 and 7; None:
everything here). Run the cells top to bottom. Rerunning skips finished runs
and evaluations.
"""

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import re
    import subprocess
    import textwrap
    import zipfile
    from pathlib import Path

    import marimo as mo

    return Path, mo, os, re, subprocess, textwrap, zipfile


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Batch 7: fine-tune under actuator limits

    1. **Setup**: clone or update the repo and install the dependencies.
    2. **Settings**: pick `PART` (0 or 1 to split over two notebooks).
    3. **Train**: 5 seeds x 1000 iterations per policy.
    4. **Evaluate**: grid, pushes, start/stop (friction 0.3 optional), with
       progress printed every minute.
    5. **Download**: the trained runs and the results (two zips).
    """)
    return


@app.cell
def _(Path, os):
    WORK = Path(os.environ.get("QGYM_WORKDIR") or Path.home() / "qgym")
    REPO = WORK / "QGym"
    TRAIN_REPO = WORK / "QGym_train"  # TRAIN_BRANCH checkout (BATCH 11)
    WARP_CACHE = WORK / "warp_cache"
    WARP_CACHE.mkdir(parents=True, exist_ok=True)

    os.environ["PATH"] = f"{Path.home() / '.local/bin'}:{os.environ['PATH']}"
    os.environ["WARP_CACHE_PATH"] = str(WARP_CACHE)
    os.environ["MPLBACKEND"] = "Agg"

    # MoLab's own venv variables would hijack the repo's uv commands; scrub them.
    _shadowing = (
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONEXECUTABLE",
    )
    ENV = {
        k: v
        for k, v in os.environ.items()
        if k not in _shadowing and not (k.startswith("UV_") and k != "UV_CACHE_DIR")
    }
    ENV["UV_PYTHON"] = "3.11"
    print(f"repo: {REPO}")
    return ENV, REPO, TRAIN_REPO, WORK


@app.cell
def _():
    BRANCH = "tripedal_full"  # evaluation scripts, earlier batches
    # BATCH 11 only: set to "tripedal_test" (the PR #19 code it trains from);
    # None skips that second checkout and its install (all other batches).
    TRAIN_BRANCH = None
    REPO_URL = "https://github.com/kandicelu7/BigRedGym.git"
    return BRANCH, REPO_URL, TRAIN_BRANCH


@app.cell
def _(BRANCH, ENV, REPO, REPO_URL, TRAIN_BRANCH, TRAIN_REPO, subprocess, textwrap):
    _script = textwrap.dedent(f"""
        set -euo pipefail
        command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
        uv python install 3.11
        for pair in "{REPO} {BRANCH}"{f' "{TRAIN_REPO} {TRAIN_BRANCH}"' if TRAIN_BRANCH else ""}; do
            set -- $pair
            if [ -d $1/.git ]; then
                git -C $1 fetch origin $2
                git -C $1 checkout $2
                git -C $1 reset --hard origin/$2
            else
                git clone --branch $2 {REPO_URL} $1
            fi
            (cd $1 && echo "$2: $(git log --oneline -1)" && uv sync -q --frozen --extra gpu --no-dev)
        done
        mkdir -p {REPO}/logs
        # Runs trained in TRAIN_REPO land in REPO/logs (evaluation, download).
        if [ -d {TRAIN_REPO}/.git ] && [ ! -L {TRAIN_REPO}/logs ]; then
            rm -rf {TRAIN_REPO}/logs
            ln -s {REPO}/logs {TRAIN_REPO}/logs
        fi
        df -h {REPO} | tail -1
    """)
    subprocess.run(["bash", "-c", _script], check=True, env=ENV)
    print("\nsetup done")
    return


@app.cell
def _(mo):
    # --- edit, then run --------------------------------------------------------
    # PART: 0 or 1 splits the two policies over two notebooks; None runs both.
    # BATCH 8: the hardware policies in one stage (tripedal_pronk,
    # go2osc_baseline; 2000 iterations from scratch). BATCH 7: the earlier
    # fine-tunes (1000 iterations from committed checkpoints).
    # BATCH 9: the 100 Hz curriculum tasks (baseline, speed tracking, even
    # load; 2500 iterations from scratch). BATCH 10: the recommended task
    # again, for a run folder the staff's go2_deploy can load (3 seeds).
    # BATCH 11: the same task trained on the PR #19 code (TRAIN_BRANCH), so
    # its snapshot lists all 54 observations directly (one seed: 2).
    # BATCH 12: the start/stop study (four reward settings + start/stop).
    # BATCH 13: the reward-value study (19 settings x 5 seeds).
    BATCH = 13
    # PART: None runs everything here; 0..NPARTS-1 takes every NPARTS-th run
    # (batches 9-13), so NPARTS notebooks share the queue.
    PART = None
    NPARTS = 2
    SEEDS = 3 if 10 <= BATCH <= 12 else 5
    SEED_IDS = [2] if BATCH == 11 else list(range(SEEDS))
    MAX_ITERATIONS = {7: 1000, 8: 2000, 9: 2500, 10: 2500, 11: 2500, 12: 2000, 13: 1500}[
        BATCH
    ]
    DEVICE = "cuda:0"
    NUM_ENVS = 4096
    EVAL_JOBS = 2  # evaluations at once on the GPU
    # Friction-0.3 pass (readiness gate; ~60% of the grid's time): leave off
    # and run it later on the runs you pick, or set True to include it.
    RUN_FRICTION = False
    # BATCH 11: no evaluation; the trained runs are exported as policy bundles.
    RUN_EVAL = BATCH != 11
    # Weights & Biases: after training (and evaluation), upload each run's
    # training curves, evaluation and run folder (scripts/wandb_upload.py).
    # Needs the WANDB_API_KEY environment variable (molab secret); skipped
    # without it. WANDB_ENTITY None: the key's default entity.
    WANDB = True
    WANDB_ENTITY = None
    WANDB_PROJECT = "tripedal-go2"

    _all = {
        7: ["deploy_robust_clip_ft2", "even2.5_deploy_track_clip_ft2"],
        8: ["go2osc_baseline", "tripedal_pronk"],
        9: [
            "go2osc_baseline_curriculum_100hz",
            "go2osc_track_curriculum_100hz",
            "go2osc_even_curriculum_100hz",
        ],
        10: ["go2osc_track"],
        11: ["go2osc_track"],
        12: [
            "baseline_startstop",
            "even2.5_startstop",
            "track2_startstop",
            "even2.5_track2_startstop",
        ],
        # go2osc_config.S13_SETTINGS
        13: [
            "s13_baseline",
            "s13_even0.5",
            "s13_even1",
            "s13_even1.5",
            "s13_even2.5",
            "s13_even3.5",
            "s13_even5",
            "s13_track0.5",
            "s13_track0.75",
            "s13_track1.25",
            "s13_track1.5",
            "s13_track2",
            "s13_track2.5",
            "s13_cot0.025",
            "s13_cot0.05",
            "s13_cot0.1",
            "s13_cot0.15",
            "s13_cot0.2",
            "s13_cot0.3",
        ],
    }[BATCH]
    # BATCH 9 and 10 split the run queue (alternate runs) instead of the policies.
    SETTINGS = _all if PART is None or BATCH >= 9 else [_all[PART]]
    # Hardware tasks (go2osc_baseline...) have their own names.
    TASKS = [s if s.startswith("go2osc_") else f"go2osc_wide_{s}" for s in SETTINGS]
    QUEUE = [(t, k) for k in SEED_IDS for t in TASKS]
    if BATCH >= 9 and PART is not None:
        QUEUE = QUEUE[PART::NPARTS]
    print(f"part {PART}: {SETTINGS}, {len(QUEUE)} runs of {MAX_ITERATIONS} iterations")
    for _t, _k in QUEUE:
        print(f"  {_t} seed{_k}")
    # W&B API key (https://wandb.ai/authorize): typed here, it is used for the
    # upload only and never saved in the notebook. A WANDB_API_KEY environment
    # variable (e.g. a molab secret) works too and takes precedence.
    wandb_key = mo.ui.text(
        kind="password", label="W&B API key (not saved)", full_width=True
    )
    wandb_key
    return (
        BATCH,
        DEVICE,
        EVAL_JOBS,
        MAX_ITERATIONS,
        NUM_ENVS,
        QUEUE,
        RUN_EVAL,
        RUN_FRICTION,
        SETTINGS,
        TASKS,
        WANDB,
        WANDB_ENTITY,
        WANDB_PROJECT,
        wandb_key,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Train

    About 40 min per run at 500 Hz physics (batches 7-8), 21 min at 100 Hz
    (batches 9-11, 2500 iterations). Time the first run before
    leaving it; rerun this cell after an interruption to continue.
    """)
    return


@app.cell
def _(BATCH, DEVICE, ENV, MAX_ITERATIONS, NUM_ENVS, QUEUE, REPO, TRAIN_REPO, re, subprocess):
    import time as _time

    # BATCH 11 trains on the PR #19 code (its logs/ is REPO/logs).
    _train_cwd = TRAIN_REPO if BATCH == 11 else REPO
    assert BATCH != 11 or (TRAIN_REPO / ".git").is_dir(), (
        'BATCH 11 needs TRAIN_BRANCH = "tripedal_test" (rerun setup)'
    )
    print(f"training from {_train_cwd}", flush=True)

    def _done(task, seed):
        return any(
            (REPO / "logs" / task).glob(f"*_seed{seed}/model_{MAX_ITERATIONS}.pt")
        )

    for _i, (_task, _seed) in enumerate(QUEUE, 1):
        if _done(_task, _seed):
            print(f"skip {_task} seed{_seed}: already trained", flush=True)
            continue
        print(f"\n=== [{_i}/{len(QUEUE)}] {_task} seed{_seed}", flush=True)
        _start = _time.monotonic()
        _cmd = [
            "uv", "run", "--frozen", "--extra", "gpu", "--no-dev", "scripts/train.py",
            "--task", _task, "--seed", str(_seed), "--run_name", f"seed{_seed}",
            "--device", DEVICE, "--headless", "--disable_wandb",
            "--num_envs", str(int(NUM_ENVS)),
            "--max_iterations", str(int(MAX_ITERATIONS)),
        ]  # fmt: skip
        _proc = subprocess.Popen(
            _cmd,
            cwd=_train_cwd,
            env=dict(ENV, PYTHONUNBUFFERED="1"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for _line in _proc.stdout:
            _m = re.search(r"Iteration (\d+)/(\d+)", _line)
            if _m and int(_m.group(1)) % 100 == 0:
                print(f"  iteration {_m.group(1)}/{_m.group(2)}", flush=True)
            elif (
                "Initialized from" in _line or "Error" in _line or "Traceback" in _line
            ):
                print(_line, end="", flush=True)
        if _proc.wait() != 0:
            print(f"!!! {_task} seed{_seed} failed with code {_proc.returncode}")
        print(f"  {(_time.monotonic() - _start) / 60:.1f} min", flush=True)
    print("\ntraining finished")
    TRAIN_DONE = True
    return (TRAIN_DONE,)


@app.cell
def _(BATCH, ENV, MAX_ITERATIONS, QUEUE, REPO, TRAIN_DONE, TRAIN_REPO, subprocess):
    assert TRAIN_DONE
    # BATCH 11: export each trained run as a policy bundle with the staff's
    # exporter, on the PR #19 code (TRAIN_REPO, whose logs/ is REPO/logs):
    # logs/policies/<task>_seed<k>/ (policy.pt, deploy_meta.json).
    BUNDLES = []
    if BATCH == 11:
        for _task, _seed in QUEUE:
            _runs = sorted(
                (REPO / "logs" / _task).glob(f"*_seed{_seed}/model_{MAX_ITERATIONS}.pt")
            )
            if not _runs:
                print(f"!!! {_task} seed{_seed}: no model_{MAX_ITERATIONS}.pt, not exported")
                continue
            _run = _runs[-1].parent
            _name = f"{_task}_seed{_seed}"
            print(f"\n=== export {_task}/{_run.name} -> logs/policies/{_name}", flush=True)
            _res = subprocess.run(
                [
                    "uv", "run", "--frozen", "--extra", "gpu", "--no-dev",
                    "python", "scripts/export_go2_policy.py",
                    "--task", _task, "--name", _name, "--run_name", _run.name,
                ],
                cwd=TRAIN_REPO,
                env=dict(ENV, PYTHONUNBUFFERED="1"),
                capture_output=True,
                text=True,
            )  # fmt: skip
            _out = [ln for ln in (_res.stdout + _res.stderr).splitlines() if ln.strip()]
            print("\n".join(_out[-4:]), flush=True)
            if _res.returncode != 0:
                print(f"!!! export failed with code {_res.returncode}")
                continue
            BUNDLES.append(REPO / "logs" / "policies" / _name)
        print(f"\nexported {len(BUNDLES)} bundle(s)")
    EXPORT_DONE = True
    return BUNDLES, EXPORT_DONE


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Evaluate

    Every trained run on this machine is evaluated (evaluations already done
    are skipped): the speed x frequency grid, standardized pushes and the
    start/stop test, plus the friction-0.3 pass if `RUN_FRICTION`. Each
    script prints its queue, a progress line per running run every minute
    (conditions done, minutes in, estimated minutes left) and `done <run>` as
    each run finishes. Interrupting loses only the runs in progress.
    """)
    return


@app.cell
def _(DEVICE, ENV, EVAL_JOBS, REPO, RUN_EVAL, RUN_FRICTION, SETTINGS, TRAIN_DONE, subprocess):
    assert TRAIN_DONE
    if not RUN_EVAL:
        print("evaluation skipped (BATCH 11)")
    else:
        # The evaluation scripts import each other from scripts/; molab's Python
        # does not put a script's folder on the import path (safe-path mode).
        _env = {k: v for k, v in ENV.items() if k != "PYTHONSAFEPATH"}
        _env["PYTHONPATH"] = str(REPO / "scripts")
        _env["PYTHONUNBUFFERED"] = "1"
        _failed = []

        def _run(args):
            cmd = ["uv", "run", "--frozen", "--extra", "gpu", "--no-dev", *args]
            print("\n$ " + " ".join(args), flush=True)
            p = subprocess.Popen(
                cmd,
                cwd=REPO,
                env=_env,
                text=True,
                bufsize=1,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            for line in p.stdout:
                if "Warning" not in line:
                    print(line, end="", flush=True)
            if p.wait():
                print(f"!!! failed with code {p.returncode}", flush=True)
                _failed.append(args[0])

        _gpu = ["--device", DEVICE, "--jobs", str(EVAL_JOBS)]
        _run(["scripts/study_eval.py", "--wide", *_gpu])
        _run(["scripts/push_eval.py", "--study", "--wide", *_gpu])
        _run(["scripts/startstop_eval.py", "--study", "--settings", *SETTINGS, *_gpu])
        if RUN_FRICTION:
            _short = ["--robots", "16", "--settle", "6", "--measure", "6"]
            _run(["scripts/study_eval.py", "--wide", *_gpu, *_short, "--friction", "0.3",
                  "--results", "friction0.3_wide"])  # fmt: skip
        if _failed:
            raise RuntimeError(f"failed: {_failed} (see above)")
        print("\nevaluation finished")
    EVAL_DONE = True
    return (EVAL_DONE,)


@app.cell
def _(
    ENV,
    EVAL_DONE,
    EXPORT_DONE,
    MAX_ITERATIONS,
    QUEUE,
    REPO,
    WANDB,
    WANDB_ENTITY,
    WANDB_PROJECT,
    subprocess,
    wandb_key,
):
    assert EVAL_DONE and EXPORT_DONE
    _key = ENV.get("WANDB_API_KEY") or wandb_key.value.strip()
    # Weights & Biases: one W&B run per trained run (curves, evaluation, run
    # folder as an artifact); re-running updates the same W&B runs.
    if not WANDB:
        print("W&B upload off (WANDB = False)")
    elif not _key:
        print("W&B upload skipped: enter the API key in the box above (or set WANDB_API_KEY)")
    else:
        _dirs = []
        for _task, _seed in QUEUE:
            _found = sorted(
                (REPO / "logs" / _task).glob(f"*_seed{_seed}/model_{MAX_ITERATIONS}.pt")
            )
            if _found:
                _dirs.append(str(_found[-1].parent))
        _cmd = [
            "uv", "run", "--frozen", "--extra", "gpu", "--no-dev",
            "python", "scripts/wandb_upload.py", *_dirs,
            "--project", WANDB_PROJECT, "--artifact",
        ] + (["--entity", WANDB_ENTITY] if WANDB_ENTITY else [])  # fmt: skip
        _res = subprocess.run(
            _cmd,
            cwd=REPO,
            env=dict(ENV, WANDB_API_KEY=_key, WANDB_SILENT="true"),
            capture_output=True,
            text=True,
        )
        print((_res.stdout + _res.stderr)[-3000:])
        if _res.returncode != 0:
            print(f"!!! W&B upload failed with code {_res.returncode}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Download

    Two zips: the trained runs (final checkpoint, saved configs and code,
    paths `logs/<task>/<run>/...`) and the evaluation results (paths
    `logs/study_results/...` and `results/study/runs/...`). Unzip both into
    the repo on your PC.
    """)
    return


@app.cell
def _(
    BATCH,
    BUNDLES,
    EVAL_DONE,
    EXPORT_DONE,
    MAX_ITERATIONS,
    PART,
    REPO,
    RUN_EVAL,
    TASKS,
    WORK,
    mo,
    zipfile,
):
    assert EVAL_DONE and EXPORT_DONE
    _tag = "both" if PART is None else f"part{PART}"
    _out = WORK / "exports"
    _out.mkdir(parents=True, exist_ok=True)

    _runs_zip = _out / f"batch{BATCH}_runs_{_tag}.zip"
    with zipfile.ZipFile(_runs_zip, "w", compression=zipfile.ZIP_STORED) as _zf:
        for _task in TASKS:
            for _run in sorted((REPO / "logs" / _task).glob("*_seed*")):
                for _f in sorted(_run.rglob("*")):
                    _keep = not _f.name.startswith("model_") or (
                        _f.name == f"model_{MAX_ITERATIONS}.pt"
                    )
                    if _f.is_file() and _keep:
                        _zf.write(_f, _f.relative_to(REPO))
                print(f"runs: {_task}/{_run.name}")
        for _bundle in BUNDLES:  # BATCH 11: logs/policies/<task>_seed<k>/
            for _f in sorted(_bundle.rglob("*")):
                if _f.is_file():
                    _zf.write(_f, _f.relative_to(REPO))
            print(f"policy bundle: logs/policies/{_bundle.name}")

    print(f"\n{_runs_zip.name}: {_runs_zip.stat().st_size / 1e6:.1f} MB")
    _downloads = [
        mo.download(
            data=lambda p=_runs_zip: p.read_bytes(),
            filename=_runs_zip.name,
            label="Download trained runs"
            + (" and policy bundles" if BUNDLES else ""),
        )
    ]
    if RUN_EVAL:
        _res_zip = _out / f"batch{BATCH}_results_{_tag}.zip"
        _n = 0
        with zipfile.ZipFile(_res_zip, "w", compression=zipfile.ZIP_DEFLATED) as _zf:
            _roots = [REPO / "logs" / "study_results", REPO / "results" / "study" / "runs"]
            for _root in _roots:
                for _f in sorted(_root.rglob("*")):
                    if _f.is_file() and any(f"{t}__" in _f.name for t in TASKS):
                        _zf.write(_f, _f.relative_to(REPO))
                        _n += 1
        print(f"{_res_zip.name}: {_n} files, {_res_zip.stat().st_size / 1e6:.1f} MB")
        _downloads.append(
            mo.download(
                data=lambda p=_res_zip: p.read_bytes(),
                filename=_res_zip.name,
                label="Download evaluation results",
            )
        )
    mo.vstack(_downloads)
    return


if __name__ == "__main__":
    app.run()
