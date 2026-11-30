"""Generate a reproducible, catalog-wide synthetic demo history."""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from random import Random
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
SCALE = {"bộ": 12, "cái": 45, "cây": 20, "chai": 10, "con": 60,
         "cuộn": 12, "kg": 25, "m3": 2, "md": 30, "tấm": 25}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(code, unit):
    return ("".join(code.upper().split()), unit.strip().casefold())


def week_start(day):
    return day - timedelta(days=day.weekday())


def generate(catalog, reference):
    rng = Random(42)
    history = defaultdict(list)
    totals = defaultdict(lambda: defaultdict(float))
    for row in reference:
        series = key(row["material_id"], row["unit"])
        history[series].append(row)
        totals[series][week_start(date.fromisoformat(row["issue_date"]))] += float(row["quantity"])
    dates = [date.fromisoformat(row["issue_date"]) for row in reference]
    first = min(dates) + timedelta(days=(-min(dates).weekday()) % 7)
    last = max(dates) - timedelta(days=(max(dates).weekday() + 1) % 7 + 6)
    weeks = [first + timedelta(weeks=i) for i in range((last - first).days // 7 + 1)]
    profiles = defaultdict(list)
    for (_, unit), values in sorted(totals.items()):
        amounts = [values.get(week, 0.0) for week in weeks]
        average = mean(amounts)
        if average:
            profiles[unit].append((average, [amount / average for amount in amounts]))
    all_profiles = [profile for choices in profiles.values() for _, profile in choices]

    rows = []
    for index, material in enumerate(sorted(catalog, key=lambda row: row["Ma_Vat_Tu"]), 1):
        code, unit = key(material["Ma_Vat_Tu"], material["Don_Vi_Tinh"])
        if (code, unit) in history:
            for row in history[code, unit]:
                rows.append({
                    **{name: row[name] for name in ("issue_id", "issue_date", "material_id", "unit", "quantity")},
                    "data_source": "synthetic_bom",
                })
            continue

        choices = profiles[unit]
        template = rng.choice(choices)[1] if choices else rng.choice(all_profiles)
        typical = median(level for level, _ in choices) if choices else SCALE.get(unit, 20)
        level = typical * rng.uniform(0.12, 1.0)
        drift = rng.uniform(-0.22, 0.35)
        phase = rng.uniform(0, math.tau)
        for offset, week in enumerate(weeks):
            # Draw from historical shapes as a simulation input, with independent scales and noise.
            shape = 0.45 + 0.55 * template[(offset + index) % len(weeks)]
            trend = 1 + drift * offset / max(1, len(weeks) - 1)
            cycle = 1 + 0.18 * math.sin(phase + offset * math.pi / 4)
            amount = level * shape * trend * cycle * rng.uniform(0.75, 1.25)
            quantity = max(1, round(amount)) if unit not in {"kg", "md", "m3"} else max(0.001, round(amount, 3))
            rows.append({
                "issue_id": f"SIM-800-{index:04}-{offset + 1:02}",
                "issue_date": (week + timedelta(days=rng.randrange(5))).isoformat(),
                "material_id": code, "unit": material["Don_Vi_Tinh"].strip(),
                "quantity": quantity, "data_source": "synthetic_catalog",
            })
    return sorted(rows, key=lambda row: (row["issue_date"], row["issue_id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundled_data = ROOT / "dulieu"
    parser.add_argument("--data-dir", type=Path, default=bundled_data if bundled_data.is_dir() else ROOT.parent / "dulieu")
    args = parser.parse_args()
    folder = args.data_dir
    catalog = read(folder / "Danh_Muc_Vat_Tu_Chuan_800.csv")
    reference = read(folder / "Lich_Su_Xuat_Kho_Mo_Phong.csv")
    rows = generate(catalog, reference)
    target = folder / "Lich_Su_Xuat_Kho_Mo_Phong_800.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows: {target}")


if __name__ == "__main__":
    main()
