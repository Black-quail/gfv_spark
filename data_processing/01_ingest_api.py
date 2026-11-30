"""Download monthly ONM survey reports."""

from pathlib import Path
from datetime import date
import argparse
import ast
import json
import os
import re
import tempfile

import pandas as pd
import requests


# ==================== STUDY CONFIG ====================
BASE = Path(os.getenv("GFV_SPARK_BASE_PATH", "data"))
TIMEOUT = 120
# ======================================================


def monthly_date_ranges(year: int) -> list[str]:
    """Generate monthly half-open date ranges for one study year."""
    start_month = 4 if year == 2020 else 1
    ranges = []

    for month in range(start_month, 13):
        start = date(year, month, 1)
        end = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
        ranges.append(start.strftime("%Y%m%d") + "-" + end.strftime("%Y%m%d"))

    return ranges


def month_tag(date_range: str) -> str:
    """Convert YYYYMMDD-YYYYMMDD to YYYY_MM using the interval start date."""
    start = date_range.split("-")[0]
    return f"{start[:4]}_{start[4:6]}"


def parse_one_object(s: str) -> dict:
    """Parse one record object from the raw API payload."""
    s = s.strip()

    try:
        return json.loads(s)
    except Exception:
        pass

    try:
        return ast.literal_eval(s)
    except Exception:
        pass

    s_py = re.sub(r"\bnull\b", "None", s)
    s_py = re.sub(r"\btrue\b", "True", s_py)
    s_py = re.sub(r"\bfalse\b", "False", s_py)

    return ast.literal_eval(s_py)


def parse_raw_api_text(raw_text: str) -> pd.DataFrame:
    """Extract flat record objects from the raw API payload and return a table."""
    text = raw_text.strip()

    if text.startswith("0\n"):
        text = text[2:].lstrip()

    obj_strings = re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not obj_strings:
        raise ValueError("No record objects found in API payload.")

    records = [parse_one_object(s) for s in obj_strings]
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=range(2020, 2025), default=2024)
    args = parser.parse_args()
    url = os.getenv("GFV_SPARK_API_URL", "")
    if not url.startswith("https://") or "{date_range}" not in url:
        parser.error("Set GFV_SPARK_API_URL to your HTTPS endpoint with a {date_range} placeholder.")
    auth = os.getenv("GFV_SPARK_API_AUTHORIZATION")
    headers = {"Authorization": auth} if auth else {}

    out_dir = BASE / "step_1" / f"step_1_{args.year}"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    with requests.Session() as session:
        for date_range in monthly_date_ranges(args.year):
            out_path = out_dir / f"step_1_{month_tag(date_range)}.csv"
            if out_path.exists():
                print(f"[{date_range}] skipping existing file")
                continue
            temp_path = None
            try:
                pointer = session.get(url.replace("{date_range}", date_range), headers=headers, timeout=TIMEOUT)
                pointer.raise_for_status()
                raw = session.get(pointer.json()["download_url"], timeout=TIMEOUT)
                raw.raise_for_status()
                frame = parse_raw_api_text(raw.text)
                with tempfile.NamedTemporaryFile("w", dir=out_dir, delete=False, encoding="utf-8", newline="") as tmp:
                    temp_path = Path(tmp.name)
                    frame.to_csv(tmp, index=False)
                temp_path.replace(out_path)
                print(f"[{date_range}] saved {len(frame):,} rows")
            except (requests.RequestException, ValueError, KeyError, TypeError, SyntaxError) as error:
                failed.append(date_range)
                print(f"[{date_range}] failed ({type(error).__name__})")
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
    if failed:
        raise SystemExit("Missing monthly downloads: " + ", ".join(failed))


if __name__ == "__main__":
    main()
