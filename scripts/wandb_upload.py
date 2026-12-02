"""Upload trained go2osc runs to Weights & Biases, one W&B run per policy.

Each W&B run (id and name <task>/<run>, grouped by task) gets:
- the training curves, from the run's vitals.jsonl (every iteration);
- the task's settings as its config (rewards, curricula, limits, seed);
- the evaluation, if it was run (logs/study_results/{runs,push_wide,startstop}):
  summary numbers, pass/fail against the readiness criteria, the speed x
  frequency grid as a table, and the heat maps in results/study/runs/;
- with --artifact, the run folder (final model_*.pt, files/ snapshot,
  vitals.jsonl) as a W&B artifact of type "policy".

Re-running updates the same W&B runs (curves are uploaded once).

Credentials: set WANDB_API_KEY (or run `wandb login`). Entity and project:
--entity / --project, else user/wandb_config.json, else the key's default
entity and project "tripedal-go2". Test without sending anything with
WANDB_MODE=offline.

    uv run --frozen python scripts/wandb_upload.py logs/go2osc_track/<run> [...]
    uv run --frozen python scripts/wandb_upload.py --task go2osc_track --artifact
    uv run --frozen python scripts/wandb_upload.py --evaluated     # every evaluated run
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "logs" / "study_results"
FIGURES = ROOT / "results" / "study" / "runs"

# Readiness criteria (as in the PR / batch scoring).
CRITERIA = {
    "falls_0.5_2": ("<=", 0.01),
    "speed_ratio": (">=", 0.85),
    "push_falls": ("<=", 0.10),
    "startstop_falls": ("<=", 0.02),
    "yaw_ratio": ("range", (0.7, 1.3)),
    "abs_lean_deg": ("<=", 3.0),
}


def run_dirs(args):
    dirs = [Path(p).resolve() for p in args.runs]
    if args.task:
        dirs += sorted(p for p in (ROOT / "logs" / args.task).glob("*") if p.is_dir())
    if args.evaluated:
        for f in sorted((RESULTS / "runs").glob("*__*.npz")):
            task, run = f.stem.split("__", 1)
            d = ROOT / "logs" / task / run
            if d.is_dir():
                dirs.append(d)
    seen, out = set(), []
    for d in dirs:
        if d not in seen and any(d.glob("model_*.pt")):
            seen.add(d)
            out.append(d)
    return out


def settings_for(task):
    """The task's settings dict from go2osc_config (empty if unknown)."""
    sys.path.insert(0, str(ROOT))
    from gym.envs.go2 import go2osc_config as oc

    if task in oc.HARDWARE_TASKS:
        return dict(oc.HARDWARE_TASKS[task])
    for prefix, table in (("go2osc_wide_", oc.WIDE_SETTINGS), ("go2osc_study_", oc.STUDY_SETTINGS)):
        if task.startswith(prefix) and task[len(prefix):] in table:
            return dict(table[task[len(prefix):]])
    return {}


def clean(value):
    """JSON-safe config values."""
    return json.loads(json.dumps(value, default=str))


def evaluation(key):
    """Summary numbers and grid table for one run, from the evaluation files."""
    out, table = {}, None
    grid = RESULTS / "runs" / f"{key}.npz"
    if grid.exists():
        g = np.load(grid, allow_pickle=True)
        cols = (g["speeds"] >= 0.5) & (g["speeds"] <= 2.0)
        out["falls_0.5_2"] = float(g["fall_rate"][:, cols].mean())
        out["falls_all"] = float(g["fall_rate"].mean())
        out["speed_ratio"] = float(g["speed_ratio"][:, cols].mean())
        out["abs_lean_deg"] = float(abs(np.nanmean(g["roll_lean"][:, cols])))
        names, legs = g["gait_names"], list(g["leg_names"])
        rows = []
        for oi, omega in enumerate(g["omegas"]):
            for si, speed in enumerate(g["speeds"]):
                counts = g["gait_counts"][oi, si]
                k = int(counts.argmax())
                rows.append([
                    float(omega), float(speed), str(names[k]),
                    float(counts[k] / max(counts.sum(), 1)),
                    float(g["fall_rate"][oi, si]), float(g["speed_ratio"][oi, si]),
                    *[float(x) for x in g["leg_shares"][oi, si]],
                ])  # fmt: skip
        table = (["frequency_hz", "speed_mps", "gait", "gait_share", "fall_rate", "speed_ratio",
                  *[f"load_{leg}" for leg in legs]], rows)  # fmt: skip
    push = RESULTS / "push_wide" / f"{key}.npz"
    if push.exists():
        p = np.load(push, allow_pickle=True)
        ok = ~p["fell_before"]
        out["push_falls"] = float((p["fell"] & ok).sum() / max(ok.sum(), 1))
    stst = RESULTS / "startstop" / f"{key}.npz"
    if stst.exists():
        s = np.load(stst, allow_pickle=True)
        out["startstop_falls"] = float(s["fell"].mean())
        out["yaw_ratio"] = float(np.nanmean(s["yaw_ratio"]))
    checks = {}
    for name, (op, limit) in CRITERIA.items():
        if name not in out:
            continue
        v = out[name]
        checks[name] = (
            v <= limit if op == "<=" else v >= limit if op == ">=" else limit[0] <= v <= limit[1]
        )
    for name, passed in checks.items():
        out[f"pass/{name}"] = bool(passed)
    if checks:
        out["pass/all_measured"] = all(checks.values())
        out["criteria_measured"] = len(checks)
    return out, table


def wandb_id(task, run):
    return re.sub(r"[^A-Za-z0-9_-]", "-", f"{task}__{run}")[:128]


def upload(d, args, wandb):
    task, run = d.parent.name, d.name
    key = f"{task}__{run}"
    seed = re.search(r"seed(\d+)", run)
    models = sorted(d.glob("model_*.pt"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    config = {
        "task": task,
        "run": run,
        "seed": int(seed.group(1)) if seed else None,
        "final_model": models[-1].name,
        "settings": clean(settings_for(task)),
    }
    w = wandb.init(
        entity=args.entity, project=args.project, id=wandb_id(task, run), name=f"{task}/{run}",
        group=task, job_type="policy", tags=[task] + ([f"seed{seed.group(1)}"] if seed else []),
        config=config, resume="allow", reinit=True,
    )  # fmt: skip
    vitals = d / "vitals.jsonl"
    if vitals.exists() and not w.summary.get("curves_uploaded"):
        n = 0
        with open(vitals) as f:
            for line in f:
                rec = json.loads(line)
                step = int(rec.pop("iteration"))
                rec = {k: v for k, v in rec.items()
                       if isinstance(v, (int, float)) and not math.isnan(v)}  # fmt: skip
                w.log(rec, step=step)
                n += 1
        w.summary["curves_uploaded"] = True
        print(f"  curves: {n} iterations")
    summary, table = evaluation(key)
    for k, v in summary.items():
        w.summary[f"eval/{k}"] = v
    if table:
        w.log({"eval/grid": wandb.Table(columns=table[0], data=table[1])})
    for png in sorted(FIGURES.glob(f"{key}*.png")):
        w.log({f"eval/{png.stem[len(key):].strip('_') or 'heatmap'}": wandb.Image(str(png))})
    if summary:
        print("  eval: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                     for k, v in summary.items() if not k.startswith("pass/")))  # fmt: skip
    if args.artifact:
        art = wandb.Artifact(wandb_id(task, run), type="policy", metadata=config)
        art.add_file(str(models[-1]), name=f"{run}/{models[-1].name}")
        if vitals.exists():
            art.add_file(str(vitals), name=f"{run}/vitals.jsonl")
        if (d / "files").is_dir():
            art.add_dir(str(d / "files"), name=f"{run}/files")
        w.log_artifact(art)
        print("  artifact: run folder")
    w.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", help="Run folders, e.g. logs/go2osc_track/<run>")
    parser.add_argument("--task", help="Every run in logs/<task>/")
    parser.add_argument("--evaluated", action="store_true", help="Every evaluated run")
    parser.add_argument("--entity")
    parser.add_argument("--project")
    parser.add_argument("--artifact", action="store_true", help="Also store the run folder")
    parser.add_argument("--dry_run", action="store_true", help="List the runs only")
    args = parser.parse_args()

    cfg_path = ROOT / "user" / "wandb_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        args.entity = args.entity or cfg.get("entity")
        args.project = args.project or cfg.get("project")
    args.project = args.project or "tripedal-go2"

    dirs = run_dirs(args)
    print(f"{len(dirs)} run(s) -> W&B {args.entity or '(default entity)'}/{args.project}")
    if args.dry_run:
        for d in dirs:
            print("  " + str(d.relative_to(ROOT)))
        return
    import wandb

    for i, d in enumerate(dirs, 1):
        print(f"[{i}/{len(dirs)}] {d.parent.name}/{d.name}", flush=True)
        upload(d, args, wandb)


if __name__ == "__main__":
    main()
