"""D-041: agreement between capacity-curve passes 1 (D-040) and 2 (D-041) on their shared cells.

    python scripts/d041_agreement.py --out results/tables/d041_agreement.json

Ratio pass 2 / pass 1 of per-user words/s (mean) and GPU words/s per shared (system, language,
users) cell; cells differing by more than 15% are flagged (D-041 rule).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from indicspec.analysis.capacity_curves import build


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    p1 = {(r["system"], r["lang"], r["users"]): r for r in build(["capacity_d040_*"])}
    p2 = {(r["system"], r["lang"], r["users"]): r for r in build(["capacity_d041_*"])}
    rows = []
    for k in sorted(set(p1) & set(p2)):
        per_user = p2[k]["mean_wps"] / p1[k]["mean_wps"]
        gpu = p2[k]["total_wps"] / p1[k]["total_wps"]
        rows.append(
            {
                "system": k[0],
                "lang": k[1],
                "users": k[2],
                "per_user_ratio": round(per_user, 3),
                "gpu_ratio": round(gpu, 3),
                "flag": abs(per_user - 1) > 0.15 or abs(gpu - 1) > 0.15,
            }
        )
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    flagged = [r for r in rows if r["flag"]]
    rs = sorted(r["per_user_ratio"] for r in rows)
    if rs:
        print(
            f"{len(rows)} shared cells; per-user ratio range {rs[0]:.2f}-{rs[-1]:.2f}, "
            f"median {rs[len(rs) // 2]:.2f}; flagged {len(flagged)}"
        )
    for r in flagged:
        print("  FLAG", r)


if __name__ == "__main__":
    main()
