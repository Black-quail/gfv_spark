"""Run manifest, task status records, atomic writes and resume validation."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .contract import sha256_file

SUCCEEDED = "SUCCEEDED"
FAILED = "FAILED"
RUNNING = "RUNNING"
BLOCKED = "BLOCKED"


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def stable_hash(obj: Any) -> str:
    """SHA-256 of a canonical JSON rendering (sorted keys, no whitespace)."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1, sort_keys=False, default=str) + "\n")


def atomic_to_parquet(df, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def atomic_to_csv(df, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def package_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "torch", "pyarrow", "matplotlib"):
        try:
            mod = __import__(name)
            out[name] = str(getattr(mod, "__version__", None))
        except Exception:  # pragma: no cover - environment dependent
            out[name] = None
    return out


THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def apply_threads(threads: Optional[int]) -> None:
    """Apply the requested torch CPU thread count before the identity is computed."""
    if threads:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - only without torch
            raise RuntimeError("--threads requires torch") from exc
        torch.set_num_threads(int(threads))


def execution_conditions() -> Dict[str, Any]:
    """Record settings that affect numerical results."""
    rec: Dict[str, Any] = {
        "python": ".".join(map(str, sys.version_info[:3])),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": package_versions(),
        "thread_env": {k: os.environ.get(k) for k in THREAD_ENV_VARS},
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        rec["torch_num_threads"] = int(torch.get_num_threads())
        rec["torch_num_interop_threads"] = int(torch.get_num_interop_threads())
    except ImportError:
        rec["torch_num_threads"] = None
        rec["torch_num_interop_threads"] = None
    return rec


def environment_record(threads: Optional[int] = None) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "threads_requested": threads,
        "packages": package_versions(),
    }
    try:
        import torch

        rec["torch_cuda_available"] = bool(torch.cuda.is_available())
        rec["torch_num_threads"] = int(torch.get_num_threads())
    except Exception:  # pragma: no cover
        rec["torch_cuda_available"] = None
    return rec


def code_hashes(repo_root: Path) -> Dict[str, str]:
    """SHA-256 of every Python source file the runner can import."""
    repo_root = Path(repo_root)
    out: Dict[str, str] = {}
    for sub in ("helper_classes", "model_scripts", "revision_pipeline"):
        for p in sorted((repo_root / sub).glob("*.py")):
            out[f"{sub}/{p.name}"] = sha256_file(p)
    return out


def file_hashes(paths: Iterable[Path]) -> Dict[str, str]:
    return {str(Path(p)): sha256_file(Path(p)) for p in paths}


class TaskStore:
    """Per-task status records under <run_dir>/tasks/<safe id>/status.json."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.root = self.run_dir / "tasks"

    @staticmethod
    def safe(task_id: str) -> str:
        return task_id.replace("/", "__").replace(" ", "_").replace("(", "").replace(")", "")

    def task_dir(self, task_id: str) -> Path:
        return self.root / self.safe(task_id)

    def status_path(self, task_id: str) -> Path:
        return self.task_dir(task_id) / "status.json"

    def read(self, task_id: str) -> Optional[Dict[str, Any]]:
        p = self.status_path(task_id)
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"state": "CORRUPT"}

    def write(self, task_id: str, record: Dict[str, Any]) -> None:
        atomic_write_json(self.status_path(task_id), record)

    def mark_running(self, task_id: str, identity: str) -> None:
        self.write(task_id, {"task_id": task_id, "state": RUNNING, "identity": identity, "started_utc": utc_now()})

    def mark_succeeded(self, task_id: str, identity: str, started: str, outputs: List[Path], extra: Dict[str, Any]) -> None:
        rel = {}
        for p in outputs:
            p = Path(p)
            rel[str(p.relative_to(self.run_dir)).replace(os.sep, "/")] = sha256_file(p)
        self.write(task_id, {
            "task_id": task_id, "state": SUCCEEDED, "identity": identity,
            "started_utc": started, "finished_utc": utc_now(), "outputs": rel, "extra": extra,
        })

    def mark_failed(self, task_id: str, identity: str, started: str, error: str) -> None:
        self.write(task_id, {"task_id": task_id, "state": FAILED, "identity": identity,
                             "started_utc": started, "finished_utc": utc_now(), "error": error})

    def mark_blocked(self, task_id: str, identity: str, reason: str) -> None:
        self.write(task_id, {"task_id": task_id, "state": BLOCKED, "identity": identity,
                             "finished_utc": utc_now(), "error": reason})

    def validate_success(self, task_id: str, identity: str) -> Optional[str]:
        """Return None when a stored success is reusable, else the reason it is not."""
        rec = self.read(task_id)
        if rec is None:
            return "no record"
        if rec.get("state") != SUCCEEDED:
            return f"state={rec.get('state')}"
        if rec.get("identity") != identity:
            return "identity changed"
        outputs = rec.get("outputs") or {}
        if not outputs:
            return "no outputs recorded"
        for rel, digest in outputs.items():
            p = self.run_dir / rel
            if not p.is_file():
                return f"missing output {rel}"
            if sha256_file(p) != digest:
                return f"output hash changed {rel}"
        return None
