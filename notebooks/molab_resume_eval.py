# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo"]
#
# [tool.marimo.runtime]
# on_cell_change = "lazy"
# ///
"""Resume the batch 13 evaluation on MoLab from a resume file.

Batch 13 (the reward-value study, go2osc_wide_s13_*) trained 95 policies in
three parts; the molab sessions stopped during the evaluation. Each part's
resume file (batch13_resume_part<N>.zip) holds that part's trained models
(logs/<task>/<run>/model_1500.pt) and the grid results already finished
(logs/study_results/runs/*.npz). This notebook restores them and evaluates
only what is missing: the rest of the speed x frequency grid, then the push
and start/stop tests. Nothing is retrained.

Run the cells top to bottom:
1. Setup (clones tripedal_full and installs it; a few minutes).
2. Pick PART (0, 1 or 2: the number in your resume file's name).
3. Upload the resume file, then unpack it.
4. Evaluate (part 0 ~4 h, part 1 ~4.5 h, part 2 ~3.5 h on a molab GPU).
5. Download the results zip and send it back.

The "download results so far" cell can be run any time (after interrupting
the evaluation cell); re-running the evaluation cell continues where it
stopped, as long as this session's files still exist. If the session is
lost, start again from a fresh copy with the same resume file plus the
results zip downloaded so far (upload both).
"""

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    import subprocess
    import textwrap
    from pathlib import Path

    return Path, mo, os, subprocess, textwrap


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Batch 13: resume the evaluation

    1. **Setup** (below).
    2. **PART**: 0, 1 or 2, the number in your file `batch13_resume_part<N>.zip`
       (or `..._small.zip`, the same files compressed).
    3. **Upload** that file in the box, then run the unpack cell.
    4. **Evaluate**, then **download** the results zip and send it back.
    """)
    return


@app.cell
def _(Path, os):
    WORK = Path(os.environ.get("QGYM_WORKDIR") or Path.home() / "qgym")
    REPO = WORK / "QGym"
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
    # Few CPU threads per process: the simulation runs on the GPU, and
    # unlimited threads in parallel evaluations can starve the notebook.
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        ENV[_var] = "2"
    BRANCH = "tripedal_full"
    REPO_URL = "https://github.com/kandicelu7/BigRedGym.git"
    print(f"repo: {REPO}")
    return BRANCH, ENV, REPO, REPO_URL, WORK


@app.cell
def _(BRANCH, ENV, REPO, REPO_URL, subprocess, textwrap):
    # Setup: clone (or update) the branch and install it.
    _script = textwrap.dedent(f"""
        set -euo pipefail
        command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
        uv python install 3.11
        if [ -d {REPO}/.git ]; then
            git -C {REPO} fetch origin {BRANCH}
            git -C {REPO} checkout {BRANCH}
            git -C {REPO} reset --hard origin/{BRANCH}
        else
            git clone --branch {BRANCH} {REPO_URL} {REPO}
        fi
        cd {REPO}
        echo "{BRANCH}: $(git log --oneline -1)"
        uv sync -q --frozen --extra gpu --no-dev
        mkdir -p logs
        echo "CPUs: $(nproc)"
        free -g | head -2 || true
        df -h {REPO} | tail -1
    """)
    subprocess.run(["bash", "-c", _script], check=True, env=ENV)
    SETUP_DONE = True
    print("\nsetup done")
    return (SETUP_DONE,)


@app.cell
def _():
    # --- edit, then run -------------------------------------------------------
    # PART: the number in your resume file's name (batch13_resume_part<N>.zip).
    PART = 0
    DEVICE = "cuda:0"
    EVAL_JOBS = 2  # evaluations at once; 1 if the session keeps stopping
    # Batch 13's 19 settings (go2osc_config.S13_SETTINGS).
    SETTINGS = [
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
    ]
    TASKS = [f"go2osc_wide_{s}" for s in SETTINGS]
    print(f"part {PART}, {len(SETTINGS)} settings, {EVAL_JOBS} evaluation(s) at once")
    return DEVICE, EVAL_JOBS, PART, SETTINGS, TASKS


@app.cell
def _(mo):
    # Upload the resume file (and, when resuming a second time, the results
    # zip downloaded so far). Up to 400 MB.
    resume_upload = mo.ui.file(
        filetypes=[".zip"],
        multiple=True,
        kind="area",
        max_size=400_000_000,
        label="Drop batch13_resume_partN.zip here (and any results zip so far)",
    )
    resume_upload
    return (resume_upload,)


@app.cell
def _(PART, REPO, SETUP_DONE, TASKS, mo, resume_upload):
    # Unpack the upload into the repo (logs/... only), then count what is there.
    import io as _io
    import zipfile as _zipfile

    assert SETUP_DONE
    mo.stop(not resume_upload.value, "Upload the resume file above, then run this cell.")
    _n = 0
    for _up in resume_upload.value:
        if f"part{PART}" not in _up.name:
            print(f"!!! {_up.name} is not a part {PART} file; check PART")
        with _zipfile.ZipFile(_io.BytesIO(_up.contents)) as _z:
            for _name in _z.namelist():
                _parts = _name.split("/")
                if _parts[0] in ("logs", "results") and ".." not in _parts:
                    _z.extract(_name, REPO)
                    _n += 1
    _models = [
        p for t in TASKS for p in (REPO / "logs" / t).glob("*/model_*.pt")
    ]
    _done = [
        p
        for p in (REPO / "logs" / "study_results" / "runs").glob("*.npz")
        if any(p.name.startswith(f"{t}__") for t in TASKS)
    ]
    RESTORED = len(_models)
    print(f"unpacked {_n} files")
    print(f"trained runs here: {RESTORED}; grid evaluations already done: {len(_done)}")
    print(f"grid evaluations left: {RESTORED - len(_done)}")
    return (RESTORED,)


@app.cell
def _(DEVICE, ENV, EVAL_JOBS, REPO, RESTORED, SETTINGS, subprocess):
    # Evaluation: the rest of the grid, then pushes and start/stop. Runs with
    # results are skipped, so re-running this cell continues where it stopped.
    assert RESTORED > 0, "unpack the resume file first"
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
    _run(["scripts/study_eval.py", "--wide", *_gpu, "--threads", "2"])
    _run(["scripts/push_eval.py", "--study", "--wide", *_gpu])
    _run(["scripts/startstop_eval.py", "--study", "--settings", *SETTINGS, *_gpu])
    if _failed:
        raise RuntimeError(f"failed: {_failed} (see above)")
    print("\nevaluation finished")
    EVAL_DONE = True
    return (EVAL_DONE,)


@app.cell
def _(PART, REPO, TASKS, WORK, mo):
    # Results so far: run any time (interrupt the evaluation cell first if it
    # is still running; re-running it afterwards continues). Also the final
    # download once the evaluation has finished.
    import zipfile as _zf_mod

    def _results_zip():
        out = WORK / "exports" / f"batch13_results_part{PART}_resumed.zip"
        out.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with _zf_mod.ZipFile(out, "w", compression=_zf_mod.ZIP_DEFLATED) as zf:
            for root in (REPO / "logs" / "study_results", REPO / "results" / "study" / "runs"):
                for f in sorted(root.rglob("*")):
                    if f.is_file() and any(f"{t}__" in f.name for t in TASKS):
                        zf.write(f, f.relative_to(REPO))
                        n += 1
        return out, n

    _zip, _n = _results_zip()
    _grid = len(list((REPO / "logs" / "study_results" / "runs").glob("go2osc_wide_s13_*.npz")))
    _push = len(list((REPO / "logs" / "study_results" / "push_wide").glob("go2osc_wide_s13_*.npz")))
    _stst = len(list((REPO / "logs" / "study_results" / "startstop").glob("go2osc_wide_s13_*.npz")))
    print(f"{_zip.name}: {_n} files, {_zip.stat().st_size / 1e6:.1f} MB")
    print(f"grid {_grid}, push {_push}, start/stop {_stst} results")
    mo.download(
        data=lambda: _zip.read_bytes(),
        filename=_zip.name,
        label="Download results (send this zip back)",
    )
    return


if __name__ == "__main__":
    app.run()
