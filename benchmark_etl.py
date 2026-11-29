from __future__ import annotations

import argparse
import json
import platform
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq
from pyspark import StorageLevel
from pyspark.sql import functions as F

from processing import ROOT, spark_session
from reporting import write_report

COLUMNS = ["material_id", "psx_id", "bom_id", "event_date", "quantity"]
STAGES = ["read", "clean", "join", "weekly"]
MATERIALS = 800
ORDERS = 100_000
BOM_LINES = 200_000


def make_inputs(root, sizes, files):
    pq.write_table(pa.table({
        "material_id": np.arange(MATERIALS), "catalog_active": np.arange(MATERIALS) % 29 != 0,
    }), root / "materials.parquet")
    pq.write_table(pa.table({
        "psx_id": np.arange(ORDERS), "psx_open": np.arange(ORDERS) % 13 != 0,
    }), root / "work_items.parquet")
    pq.write_table(pa.table({
        "bom_id": np.arange(BOM_LINES), "bom_active": np.arange(BOM_LINES) % 31 != 0,
    }), root / "bom.parquet")
    dates = pd.date_range("2026-01-05", periods=182).strftime("%Y-%m-%d").to_numpy()
    for size in sizes:
        for fmt in ("csv", "parquet"):
            (root / str(size) / fmt).mkdir(parents=True)
        for part, start in enumerate(range(0, size, (size + files - 1) // files)):
            ids = np.arange(start, min(size, start + (size + files - 1) // files))
            data = pa.table({
                "material_id": (ids % MATERIALS).astype(str),
                "psx_id": ((ids * 13 + ids // 313) % ORDERS).astype(str),
                "bom_id": ((ids * 17 + ids // 101) % BOM_LINES).astype(str),
                "event_date": dates[(ids // 17) % len(dates)],
                "quantity": np.where(ids % 97 == 0, "invalid", ((ids * 17) % 101 + 1).astype(str)),
            })
            for fmt, writer in (("csv", arrow_csv.write_csv), ("parquet", pq.write_table)):
                writer(data, root / str(size) / fmt / f"part-{part:03}.{fmt}")


def pandas_etl(root, paths, fmt):
    elapsed = defaultdict(float)
    start = perf_counter()
    dims = [pd.read_parquet(root / f"{name}.parquet") for name in ("materials", "work_items", "bom")]
    elapsed["read"] += perf_counter() - start
    groups = Counter()
    counts = [0, 0, 0]
    for path in paths:
        start = perf_counter()
        data = pd.read_csv(path, dtype="string[pyarrow]") if fmt == "csv" else pd.read_parquet(path)
        elapsed["read"] += perf_counter() - start
        counts[0] += len(data)

        start = perf_counter()
        data["quantity"] = pd.to_numeric(data["quantity"].str.strip(), errors="coerce")
        data["event_date"] = pd.to_datetime(data["event_date"].str.strip(), format="%Y-%m-%d", errors="coerce")
        data = data.loc[data["quantity"].gt(0) & data["event_date"].notna()].copy()
        for key in COLUMNS[:3]:
            data[key] = data[key].str.strip().astype("int64")
        data["quantity"] = data["quantity"].astype("int64")
        elapsed["clean"] += perf_counter() - start
        counts[1] += len(data)

        start = perf_counter()
        for key, dim in zip(COLUMNS[:3], dims, strict=True):
            data = data.merge(dim, on=key, how="inner")
            data = data.loc[data[dim.columns[1]]]
        elapsed["join"] += perf_counter() - start
        counts[2] += len(data)

        start = perf_counter()
        day = data["event_date"]
        data["week"] = (day - pd.to_timedelta(day.dt.day_of_week, unit="D")).dt.strftime("%Y-%m-%d")
        groups.update(data.groupby(["material_id", "week"])["quantity"].sum().to_dict())
        elapsed["weekly"] += perf_counter() - start
    return elapsed, tuple(counts), dict(groups)


def spark_etl(spark, root, paths, fmt):
    elapsed = {}
    cached = []
    counts = []

    def stage(name, create):
        start = perf_counter()
        frame = create().persist(StorageLevel.MEMORY_AND_DISK)
        cached.append(frame)
        counts.append(frame.count())
        elapsed[name] = perf_counter() - start
        if len(cached) > 1:
            cached.pop(0).unpersist(blocking=True)
        return frame

    try:
        if fmt == "csv":
            schema = ", ".join(f"{name} STRING" for name in COLUMNS)
            source = lambda: spark.read.schema(schema).option("header", True).csv([p.as_uri() for p in paths])
        else:
            source = lambda: spark.read.parquet(*(p.as_uri() for p in paths))
        raw = stage("read", source)
        clean = stage("clean", lambda: raw.select(
            *(F.trim(column).cast("long").alias(column) for column in COLUMNS[:3]),
            F.expr("try_cast(trim(event_date) as date)").alias("event_date"),
            F.expr("try_cast(trim(quantity) as long)").alias("quantity"),
        ).where("quantity > 0 AND event_date IS NOT NULL"))

        def join():
            joined = clean
            for key, name in zip(COLUMNS[:3], ("materials", "work_items", "bom"), strict=True):
                dimension = spark.read.parquet((root / f"{name}.parquet").as_uri())
                joined = joined.join(dimension.where(F.col(dimension.columns[1])).select(key), key, "inner")
            return joined

        joined = stage("join", join)
        start = perf_counter()
        result = joined.groupBy("material_id", F.trunc("event_date", "week").alias("week")).agg(
            F.sum("quantity").alias("total")
        ).collect()
        elapsed["weekly"] = perf_counter() - start
        return elapsed, tuple(counts), {(r.material_id, r.week.isoformat()): r.total for r in result}
    finally:
        for frame in cached:
            frame.unpersist(blocking=True)


def measure(root, size, fmt, repeats, runner, engine, spark=None, reference=None):
    paths = sorted((root / str(size) / fmt).glob(f"*.{fmt}"))
    stats = []
    totals = []
    for trial in range(repeats + 1):
        start = perf_counter()
        durations, counts, grouped = runner(root, paths, fmt)
        total = perf_counter() - start
        result = (counts, grouped)
        if reference is None:
            reference = result
        if result != reference or counts[0] != size:
            raise AssertionError(f"Kết quả ETL không đồng nhất: {engine} / {fmt} / {size:,} / lần {trial}.")
        if trial:
            stats.append(durations)
            totals.append(total)
    return {
        "engine": engine, "format": fmt, "rows": size, "input_files": len(paths),
        "input_bytes": sum(path.stat().st_size for path in paths),
        "clean_rows": counts[1], "joined_rows": counts[2], "groups": len(grouped),
        "repeats": repeats, "parallelism": spark.sparkContext.defaultParallelism if spark else 1,
        "shuffle_partitions": int(spark.conf.get("spark.sql.shuffle.partitions")) if spark else 0,
        **{f"{stage}_seconds": median(row[stage] for row in stats) for stage in STAGES},
        "total_seconds": median(totals), "total_min_seconds": min(totals), "total_max_seconds": max(totals),
        "os": platform.system(),
    }, reference


def main():
    parser = argparse.ArgumentParser(description="Đo ETL CSV/Parquet có đối chiếu kết quả giữa Spark và Pandas.")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1_000_000, 5_000_000])
    parser.add_argument("--files", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--masters", nargs="+", default=["local[2]", "local[*]"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if min(*args.sizes, args.files, args.repeats) < 1 or len(set(args.sizes)) != len(args.sizes):
        parser.error("Dùng số dương và các quy mô khác nhau.")
    args.output.mkdir(parents=True, exist_ok=True)
    args.output = args.output.resolve()
    records, references = [], {}
    cases = [(size, fmt) for size in args.sizes for fmt in ("csv", "parquet")]
    with tempfile.TemporaryDirectory(dir=args.output, prefix=".etl-") as working:
        root = Path(working)
        make_inputs(root, args.sizes, args.files)
        for size, fmt in cases:
            record, references[size] = measure(root, size, fmt, args.repeats, pandas_etl, "Pandas",
                                               reference=references.get(size))
            records.append(record)
            print(f"Pandas {fmt} {size}: {record['total_seconds']:.3f}s", flush=True)
        for master in args.masters:
            spark = spark_session(master)
            try:
                spark.conf.set("spark.sql.shuffle.partitions", max(8, spark.sparkContext.defaultParallelism))
                for size, fmt in cases:
                    record, _ = measure(root, size, fmt, args.repeats,
                                        lambda base, paths, kind: spark_etl(spark, base, paths, kind),
                                        f"Spark {master}", spark, references[size])
                    records.append(record)
                    print(f"Spark {master} {fmt} {size}: {record['total_seconds']:.3f}s", flush=True)
            finally:
                spark.stop()
    # Publish only when every engine and input format reconciles.
    pending = args.output / ".benchmark_etl.pending.csv"
    pd.DataFrame(records).to_csv(pending, index=False)
    pending.replace(args.output / "benchmark_etl.csv")
    metadata = args.output / "metadata.json"
    if metadata.is_file():
        write_report(args.output, json.loads(metadata.read_text(encoding="utf-8")))
    print(f"ETL benchmark: {args.output / 'benchmark_etl.csv'}")


if __name__ == "__main__":
    main()
