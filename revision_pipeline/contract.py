"""Read the analysis specification and verify its checksums."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

EVAL_YEARS = (2022, 2023, 2024)
# Fold ids used by the primary results predictions (2021 = fold 0 is ensemble-only).
FOLD_OF_YEAR = {2021: 0, 2022: 1, 2023: 2, 2024: 3}
YEAR_OF_FOLD = {v: k for k, v in FOLD_OF_YEAR.items()}

RATE_FEATURES = ("p_tilde", "p_tilde_lag_1")


class ContractError(RuntimeError):
    """Raised when the frozen contract cannot be verified or is violated."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class FrozenContract:
    contract_path: Path
    protocol_path: Path
    receipt_path: Path
    contract_sha256: str
    protocol_sha256: str
    data: Dict[str, Any]

    @property
    def version(self) -> str:
        return str(self.data["version"])

    @property
    def weight_cap(self) -> float:
        return float(self.data["population"]["weight"]["cap"])

    @property
    def weight_capped_mean(self) -> float:
        return float(self.data["population"]["weight"]["capped_mean"])

    @property
    def retained_cbsas(self) -> int:
        return int(self.data["population"]["weight"]["retained_cbsas"])

    @property
    def all_rows_by_fold(self) -> List[int]:
        return [int(x) for x in self.data["population"]["ALL_rows_by_fold"]]

    @property
    def n5_rows_by_fold(self) -> List[int]:
        return [int(x) for x in self.data["population"]["n_ge5"]["rows_by_fold"]]

    @property
    def n5_pos_by_fold(self) -> List[int]:
        return [int(x) for x in self.data["population"]["n_ge5"]["positives_by_fold"]]

    @property
    def bootstrap_B(self) -> int:
        return int(self.data["bootstrap"]["seed"]["B"])

    @property
    def bootstrap_seed(self) -> int:
        return int(self.data["bootstrap"]["seed"]["value"])

    @property
    def comparison_groups(self) -> List[Dict[str, Any]]:
        return list(self.data["bootstrap"]["comparisons"]["groups"])

    @property
    def n5_marginal_rows(self) -> List[str]:
        return list(self.data["bootstrap"]["n_ge5_marginal_CI"]["rows"])

    @property
    def fit_count(self) -> Dict[str, int]:
        return {k: int(v) for k, v in self.data["analyses"]["fit_count"].items() if k != "note"}

    def identity(self) -> Dict[str, str]:
        return {
            "version": self.version,
            "output_contract_sha256": self.contract_sha256,
            "analysis_protocol_sha256": self.protocol_sha256,
        }


def load_frozen_contract(receipt_path: Path, specification_root: Path) -> FrozenContract:
    """Verify the specification files listed in the receipt."""
    receipt_path = Path(receipt_path)
    specification_root = Path(specification_root)
    if not receipt_path.is_file():
        raise ContractError(f"Freeze receipt not found: {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    if str(receipt.get("status")) != "FROZEN":
        raise ContractError("Freeze receipt status is not FROZEN")

    files = receipt.get("files", {})
    paths: Dict[str, Path] = {}
    digests: Dict[str, str] = {}
    for key in ("analysis_protocol.md", "output_contract.json"):
        if key not in files:
            raise ContractError(f"Receipt lacks {key}")
        p = specification_root / str(files[key]["path"])
        if not p.is_file():
            raise ContractError(f"Frozen file missing: {p}")
        actual = sha256_file(p)
        expected = str(files[key]["sha256"])
        if actual != expected:
            raise ContractError(f"Frozen file hash mismatch for {key}: {actual} != {expected}")
        paths[key] = p
        digests[key] = actual

    data = json.loads(paths["output_contract.json"].read_text(encoding="utf-8-sig"))
    if str(data.get("status")) != "FROZEN" or str(data.get("version")) != str(receipt.get("version")):
        raise ContractError("Contract status/version does not match the receipt")

    contract = FrozenContract(
        contract_path=paths["output_contract.json"],
        protocol_path=paths["analysis_protocol.md"],
        receipt_path=receipt_path,
        contract_sha256=digests["output_contract.json"],
        protocol_sha256=digests["analysis_protocol.md"],
        data=data,
    )
    validate_contract_scope(contract)
    return contract


def validate_contract_scope(contract: FrozenContract) -> None:
    """Check the specified fits, predictors and bootstrap settings."""
    d = contract.data
    fc = contract.fit_count
    if (fc.get("predictor_group_ablation"), fc.get("training_duration_sensitivity"), fc.get("lag_only"), fc.get("total")) != (18, 6, 3, 27):
        raise ContractError(f"Unexpected fit_count in contract: {fc}")
    if d["analyses"]["current_rate_baseline"]["features"] != ["p_tilde"]:
        raise ContractError("Lag-only feature set differs from ['p_tilde']")
    if list(d["analyses"]["predictor_group_ablation"]["conditions"]["rates_only"]) != list(RATE_FEATURES):
        raise ContractError("predictor_group_ablation rates_only condition differs from the two rate features")
    if [int(y) for y in d["analyses"]["predictor_group_ablation"]["folds"]] != list(EVAL_YEARS):
        raise ContractError("predictor_group_ablation folds differ from 2022-2024")
    if int(d["bootstrap"]["seed"]["value"]) != 20260901 or int(d["bootstrap"]["seed"]["B"]) != 2000:
        raise ContractError("Bootstrap seed/B differ from the frozen values")
    ids = [g["id"] for g in contract.comparison_groups]
    if ids != ["existing", "lag_only", "predictor_group_ablation", "training_duration_sensitivity"]:
        raise ContractError(f"Unexpected comparison groups: {ids}")
