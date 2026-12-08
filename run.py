from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

from benchmark import benchmark
from drive_dataset import DEFAULT_ISSUE_TYPES, INVENTORY, ISSUES, MANIFEST, prepare_tables, train_from_issues
from forecasting import build_forecasts
from processing import (
    ROOT, add_catalog, clean_events, load_bom, load_issues, order_plan, spark_session,
    verified_psx_plan, weekly_demand,
)
from reporting import write_report


def export(frame, output, name, order, parquet=False):
    # Demo exports are small. Spark performs the joins and aggregation before collection.
    records = frame.orderBy(*order).collect()
    result = pd.DataFrame.from_records(records, columns=frame.columns)
    result.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    if parquet:
        result.to_parquet(output / f"{name}.parquet", index=False, compression="snappy")
    return result


def run(args, spark, output):
    materials, work, bom, links = load_bom(spark, args.data_dir, args.catalog)
    clean_bom, _ = clean_events(bom)
    source = load_issues(spark, args.issues) if args.issues else bom
    valid, rejected = clean_events(source)
    if args.issues:
        bom_labels = clean_bom.groupBy("material_id", "unit").agg(
            F.min("source_material_name").alias("source_material_name"),
            F.min("source_group").alias("source_group"),
        )
        valid = valid.join(bom_labels, ["material_id", "unit"], "left")
    if args.issues and valid.groupBy("issue_id").count().where("count > 1").limit(1).count():
        raise ValueError("Có issue_id trùng với nội dung khác nhau. Kiểm tra lại tệp xuất kho.")
    events = add_catalog(valid, materials).cache()
    bounds = events.agg(F.min("event_date").alias("first"), F.max("event_date").alias("last")).first()
    if bounds.first is None:
        raise ValueError("Không có giao dịch hợp lệ trong nguồn dự báo.")
    first = args.observed_from or bounds.first
    last = args.observed_through or bounds.last
    if first > bounds.first or last < bounds.last:
        raise ValueError("Khoảng quan sát phải chứa toàn bộ ngày dữ liệu hợp lệ.")

    bom_materials = clean_bom.select("material_id").distinct().withColumn("has_bom", F.lit(True))
    catalog = materials.join(bom_materials, "material_id", "left").fillna({"has_bom": False})
    material_table = export(catalog, output, "materials", ["material_id", "unit"], parquet=True)
    work_table = export(work, output, "work_items", ["psx_id", "item_name"], parquet=True)
    links_table = export(links, output, "psx_links", ["order_id", "psx_id"])
    event_table = export(events, output, "demand_events", ["event_date", "material_id", "unit"], parquet=True)
    synthetic_rows = event_table.get("data_source", pd.Series(dtype=str)).isin(
        ["synthetic_bom", "synthetic_catalog"]
    )
    synthetic = synthetic_rows.any()
    if synthetic and not synthetic_rows.all():
        raise ValueError("Tách dữ liệu xuất kho mô phỏng và dữ liệu thực thành hai lần chạy.")
    source_counts = event_table["data_source"].value_counts().astype(int).to_dict() if synthetic else {}
    export(weekly_demand(spark, events, first, last), output, "weekly_demand",
           ["material_id", "unit", "week"], parquet=True)
    weekly = pd.read_parquet(output / "weekly_demand.parquet")
    rejected_count = rejected.count()
    if rejected_count:
        export(rejected, output, "rejected_events", ["material_id", "unit"])
    events.unpersist()

    context = {
        "source": "synthetic_issues" if synthetic else "issues" if args.issues else "bom",
        "synthetic_issue_counts": source_counts,
        "source_first": str(bounds.first), "source_last": str(bounds.last),
        "observed_from": str(first), "observed_through": str(last),
        "catalog_rows": len(material_table), "work_rows": len(work_table),
        "catalog_bom_codes": int(material_table.loc[material_table["has_bom"], "material_id"].nunique()),
        "events": len(event_table), "rejected_events": rejected_count,
        "catalog_matched_events": int(event_table["catalog_match"].sum()),
        "psx_link_counts": {key: int(value) for key, value in links_table["status"].value_counts().items()},
        "psx_audit": {
            "total": len(links_table),
            "raw_unique": int(links_table["raw_candidate_count"].eq(1).sum()),
            "normalized_unique": int(links_table["candidate_count"].eq(1).sum()),
            "reasons": {key: int(value) for key, value in links_table["reason"].value_counts().items()},
        },
        "intermediate_storage": "parquet_snappy",
        "weekly_rows": len(weekly), "weekly_series": len(weekly[["material_id", "unit"]].drop_duplicates()),
        "spark_version": spark.version, "pandas_version": pd.__version__,
        "spark_master": spark.sparkContext.master, "os": platform.platform(),
        "logical_cpus": os.cpu_count(), "python_version": platform.python_version(),
    }
    if args.psx_schedule:
        mapped, plan = verified_psx_plan(spark, args.psx_schedule, work, bom)
        result = export(mapped, output, "psx_schedule_audit", ["psx_id", "item_id"])
        totals = export(plan, output, "order_material_plan", ["week", "material_id", "unit", "supply_type"])
        context["psx_schedule"] = {
            "lines": len(result), "plan_rows": len(totals),
            "statuses": {key: int(value) for key, value in result["bom_status"].value_counts().items()},
        }
    elif args.orders:
        orders, plan = order_plan(spark, args.orders, bom)
        order_table = export(orders, output, "orders", ["order_date", "order_line_id"])
        plan_table = export(plan, output, "order_material_plan", ["week", "material_id", "unit", "supply_type"])
        context["orders"] = {
            "lines": len(order_table), "orders": int(order_table["order_id"].nunique()),
            "matches": {key: int(value) for key, value in order_table["bom_status"].value_counts().items()},
            "synthetic": bool("data_source" in order_table and order_table["data_source"].eq("synthetic_bom").any()),
            "plan_rows": len(plan_table),
        }
    context.update(build_forecasts(weekly, last, args.horizon, output))
    if not args.skip_benchmark:
        benchmark(spark, args.sizes, args.repeats).to_csv(output / "benchmark.csv", index=False)
    (output / "metadata.json").write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output, context, args.output / "benchmark_etl.csv")


def main():
    parser = argparse.ArgumentParser(description="Xử lý Spark, dự báo vật tư và thực nghiệm hiệu năng.")
    bundled_data = ROOT / "dulieu"
    parser.add_argument("--data-dir", type=Path, help="Thư mục dữ liệu định dạng demo cũ")
    parser.add_argument("--clean-data", type=Path, help="Thư mục CSV sạch xuất từ dữ liệu Drive")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--catalog", type=Path, help="Chỉ định CSV danh mục vật tư")
    parser.add_argument("--issues", type=Path, help="CSV lịch sử xuất kho")
    parser.add_argument("--issue-types", nargs="+", type=lambda value: value.upper(),
                        help="Các mã loại chứng từ dùng để dự báo; mặc định PX với bảng kê nhập vào")
    plan_source = parser.add_mutually_exclusive_group()
    plan_source.add_argument("--orders", type=Path, help="CSV đơn hàng theo dòng sản phẩm")
    plan_source.add_argument("--psx-schedule", type=Path, help="CSV lịch PSX và liên kết BOM đã xác nhận")
    parser.add_argument("--observed-from", type=date.fromisoformat, help="Ngày bắt đầu quan sát YYYY-MM-DD")
    parser.add_argument("--observed-through", type=date.fromisoformat, help="Ngày kết thúc quan sát YYYY-MM-DD")
    parser.add_argument("--master", default="local[2]")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1_200, 120_000, 1_200_000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    if min(args.horizon, args.repeats, *args.sizes) < 1:
        parser.error("horizon, sizes và repeats phải là số nguyên dương.")
    clean_folder = ROOT.parent / "Du_lieu_sach"
    legacy_inputs = (args.data_dir, args.catalog, args.orders, args.psx_schedule)
    if args.clean_data and any(legacy_inputs):
        parser.error("--clean-data dùng bộ CSV mới. Bỏ --data-dir, --catalog, --orders và --psx-schedule.")
    if not any(legacy_inputs) and not args.clean_data and (clean_folder / MANIFEST).is_file():
        args.clean_data = clean_folder
    bundle_path = args.clean_data / f"{ISSUES}.csv" if args.clean_data else None
    args.bundle_issues = bool(bundle_path and bundle_path.is_file() and
                              (args.issues is None or args.issues.resolve() == bundle_path.resolve()))
    if args.bundle_issues:
        args.issues = bundle_path
        args.issue_types = args.issue_types or list(DEFAULT_ISSUE_TYPES)
    if args.issue_types and (not args.clean_data or not args.issues):
        parser.error("--issue-types cần dữ liệu xuất kho của chế độ --clean-data.")
    args.data_dir = args.data_dir or (bundled_data if bundled_data.is_dir() else ROOT.parent / "dulieu")
    args.output = args.output or (ROOT / "outputs" / "drive" if args.clean_data else ROOT / "outputs")
    existing_metadata = args.output / "metadata.json"
    if existing_metadata.is_file():
        prior = json.loads(existing_metadata.read_text(encoding="utf-8"))
        if (prior.get("dataset") == "drive_clean") != bool(args.clean_data):
            parser.error("Thư mục đầu ra đang chứa kết quả của bộ dữ liệu khác. Dùng --output để chọn thư mục riêng.")
    args.output.mkdir(parents=True, exist_ok=True)
    spark = spark_session(args.master)
    try:
        with tempfile.TemporaryDirectory(dir=args.output, prefix=".run-") as staging:
            staged = Path(staging)
            if args.clean_data:
                bundle_id, table_rows, extras = prepare_tables(spark, args.clean_data, staged)
                metadata = {"dataset": "drive_clean", "bundle_id": bundle_id, "table_rows": table_rows,
                            "forecast_ready": False, "spark_version": spark.version, "inventory_id": extras[INVENTORY],
                            "issues_id": extras[ISSUES]}
                if args.issues:
                    metadata.update(train_from_issues(spark, args, staged))
                (staged / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            else:
                run(args, spark, staged)
                for optional in ("benchmark.csv", "benchmark.png", "rejected_events.csv",
                                 "orders.csv", "order_material_plan.csv", "psx_schedule_audit.csv"):
                    if not (staged / optional).exists():
                        (args.output / optional).unlink(missing_ok=True)
            for path in sorted(staged.iterdir(), key=lambda file: file.name == "metadata.json"):
                path.replace(args.output / path.name)
    finally:
        spark.stop()
    print(f"Outputs: {ascii(str(args.output.resolve()))}")


if __name__ == "__main__":
    main()
