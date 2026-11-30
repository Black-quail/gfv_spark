"""Plan, run and inspect the forecast analyses."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

STAGES = {"preflight": ("preflight",), "fit": ("fit",), "eval": ("eval",), "all": ("preflight", "fit", "eval")}


def _logging(run_dir: Path = None) -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if run_dir is not None:
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(run_dir / "logs" / "run.log", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)


def _production(args):
    from .config import default_paths, production_settings
    from .contract import load_frozen_contract
    from .runner import Runner
    from .sources import expected_hashes

    paths = default_paths(Path(args.run_dir), project_root=args.project_root, data_dir=args.data_dir,
                          primary_run=args.primary_run, specification_root=args.specification_root,
                          weekly_counts=args.weekly_counts, primary_fold_mean=args.primary_fold_mean)
    contract = load_frozen_contract(paths.receipt, paths.specification_root)
    settings = production_settings(contract)
    expected = expected_hashes(paths.source_identity_checks, paths.specification_root / "analysis_specification" / "input_provenance_checks.json")
    for p in (paths.primary_run, paths.data_dir, paths.weekly_counts):
        if not Path(p).exists():
            raise SystemExit(f"Required source not found: {p}")
    run_dir = Path(paths.run_dir).resolve()
    for protected in (paths.data_dir.resolve(), Path(paths.primary_run).resolve(), (paths.project_root / "analysis_inputs").resolve(),
                      paths.weekly_counts.resolve().parent, paths.primary_fold_mean.resolve().parent,
                      paths.specification_root.resolve() / "analysis_specification"):
        if run_dir == protected or protected in run_dir.parents:
            raise SystemExit(f"Refusing to write inside an existing result directory: {protected}")
    return Runner(paths, settings, contract, expected=expected, threads=args.threads)


def _print_plan(runner, stages, only) -> None:
    rows = runner.plan_rows(stages, only)
    fits = [r for r in rows if r["stage"] == "fit"]
    for r in rows:
        print(f"{r['action']:6s} {r['stage']:9s} {r['task']}  [{r['reason']}]")
    print(f"\n{len(rows)} tasks selected, {len(fits)} model fits; "
          f"{sum(r['action'] == 'run' for r in rows)} to run, {sum(r['action'] == 'reuse' for r in rows)} reusable.")


def cmd_plan(args) -> int:
    from .config import default_paths
    from .contract import load_frozen_contract
    from .ledger import build_ledger, check_ledger

    paths = default_paths(Path(args.run_dir or "."), project_root=args.project_root, specification_root=args.specification_root)
    contract = load_frozen_contract(paths.receipt, paths.specification_root)
    tasks = build_ledger(contract)
    counts = check_ledger(tasks, contract)
    out = {"contract": contract.identity(), "fit_counts": counts,
           "tasks": [{"id": t.id, "stage": t.stage, "analysis": t.analysis, "deps": list(t.deps)} for t in tasks],
           "comparison_groups": [g["id"] for g in contract.comparison_groups]}
    print(json.dumps(out, indent=1) if args.json else
          f"contract v{contract.version} verified; fits {counts}; tasks {len(tasks)}; groups {out['comparison_groups']}")
    return 0


def cmd_run(args) -> int:
    runner = _production(args)
    stages = STAGES[args.stage]
    if not args.execute:
        runner.compute_identity()
        print("DRY-RUN (no --execute): nothing is written.\n")
        _print_plan(runner, stages, args.only)
        return 0
    _logging(Path(args.run_dir))
    runner.bind(" ".join(sys.argv))
    ok = runner.run(stages, args.only, keep_going=args.keep_going)
    runner.close_invocation("SUCCEEDED" if ok else "FAILED")
    return 0 if ok else 2


def cmd_status(args) -> int:
    from .state import TaskStore

    store = TaskStore(Path(args.run_dir))
    man = Path(args.run_dir) / "run_manifest.json"
    if not man.is_file():
        print("No run manifest in", args.run_dir)
        return 1
    m = json.loads(man.read_text(encoding="utf-8"))
    for tid, st in (m.get("task_status") or {}).items():
        print(f"{st:10s} {tid}")
    return 0


def cmd_toy(args) -> int:
    from .toy import run_toy

    return run_toy(Path(args.out), execute=args.execute, threads=args.threads)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="revision_pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project-root", type=Path, default=None, help="Spark project root")
    common.add_argument("--specification-root", type=Path, default=None, help="directory containing analysis_specification/; defaults to this repository")
    p = sub.add_parser("plan", parents=[common])
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_plan)
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--run-dir", type=Path, required=True, help="new production directory (never an existing result folder)")
    r.add_argument("--data-dir", type=Path, default=None, help="step-6 CSV folder (GFV_SPARK_DATA_DIR)")
    r.add_argument("--primary-run", type=Path, default=None, help="primary results run folder (SPARK_PRIMARY_RUN)")
    r.add_argument("--weekly-counts", type=Path, default=None, help="preserved weekly-count aggregate parquet")
    r.add_argument("--primary-fold-mean", type=Path, default=None, help="saved primary fold-mean AP reference CSV")
    r.add_argument("--stage", choices=sorted(STAGES), default="all")
    r.add_argument("--only", nargs="*", default=None, help="task id glob(s); a subset never marks other tasks complete")
    r.add_argument("--execute", action="store_true", help="required to write or fit anything")
    r.add_argument("--keep-going", action="store_true", help="continue independent tasks after a failure")
    r.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("status")
    s.add_argument("--run-dir", type=Path, required=True)
    s.set_defaults(fn=cmd_status)
    t = sub.add_parser("toy")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--execute", action="store_true")
    t.add_argument("--threads", type=int, default=None)
    t.set_defaults(fn=cmd_toy)
    args = ap.parse_args(argv)
    return int(args.fn(args))
