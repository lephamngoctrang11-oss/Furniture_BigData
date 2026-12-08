from __future__ import annotations

import hashlib
import json

TABLES = (
    "danh_muc_vat_tu", "psx_hang_muc", "tracking_psx", "tien_do_san_xuat", "tien_do_lien_ket_psx",
    "chiet_tinh_thanh_vien", "bom_phat_hanh", "theo_doi_mua", "nhan_hang",
    "doi_chieu_khoa_psx", "dong_can_kiem_tra",
)
MANIFEST = "tom_tat_kiem_tra.json"
INVENTORY = "ton_kho"
ISSUES = "xuat_kho"
DEFAULT_ISSUE_TYPES = ("PX",)
DATE_FIELDS = {"psx_date", "delivery_plan_date", "entry_date", "request_date", "need_date", "received_date",
               "stock_date", "issue_date"}
COUNT_FIELDS = {"source_row", "receipt_slot", "receipt_rows_with_quantity", "priority",
                "psx_lines", "estimate_lines", "bom_lines"}
QUANTITY_FIELDS = {
    "psx_quantity", "item_quantity", "boq_quantity", "rate", "total_quantity", "requested_quantity",
    "to_buy_quantity", "stock_used_quantity", "received_reported", "pending_reported",
    "receipt_total_from_slots", "receipt_difference", "received_quantity", "stock_quantity", "quantity",
}
BOOLEAN_FIELDS = {"unit_conflicts_with_master", "factory_made", "eligible_for_review_totals", "duplicate_candidate"}


def bundle_metadata(folder):
    content = (folder / MANIFEST).read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


def inventory_id(folder):
    return csv_id(folder, INVENTORY)


def csv_id(folder, name):
    try:
        return hashlib.sha256((folder / f"{name}.csv").read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def prepare_tables(spark, folder, output):
    import pyarrow.parquet as pq
    from pyspark.sql import functions as F

    manifest, fingerprint = bundle_metadata(folder)
    extras = {name: csv_id(folder, name) for name in (INVENTORY, ISSUES)}
    row_counts = {}
    names = (*TABLES, *(name for name, digest in extras.items() if digest))
    for name in names:
        path = folder / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        # The cleaner uses Python CSV's double-quote escaping, including in product descriptions.
        raw = spark.read.options(header=True, encoding="UTF-8", multiLine=True, escape='"', mode="FAILFAST").csv(
            path.resolve().as_uri()
        )
        typed = []
        for field in raw.columns:
            dtype = (
                "date" if field in DATE_FIELDS else "long" if field in COUNT_FIELDS
                else "double" if field in QUANTITY_FIELDS else "boolean" if field in BOOLEAN_FIELDS else None
            )
            typed.append(F.col(field).cast(dtype).alias(field) if dtype else F.col(field))
        data = raw.select(*typed).toArrow()
        if name in TABLES:
            expected = manifest["audit_rows"] if name == "dong_can_kiem_tra" else manifest["table_rows"][name]
            if data.num_rows != expected:
                raise ValueError(f"{name}: manifest ghi {expected} dòng, Spark đọc được {data.num_rows}.")
        row_counts[name] = data.num_rows
        pq.write_table(data, output / f"{name}.parquet", compression="snappy")
        print(f"Parquet {name}: {data.num_rows:,} rows", flush=True)
    if bundle_metadata(folder)[1] != fingerprint or any(csv_id(folder, name) != digest for name, digest in extras.items()):
        raise ValueError("Bộ CSV đã thay đổi trong lúc chạy. Hãy chạy lại sau khi làm sạch xong.")
    return fingerprint, row_counts, extras


def train_from_issues(spark, args, output):
    import pandas as pd
    import pyarrow.parquet as pq
    from pyspark.sql import functions as F

    from forecasting import build_forecasts
    from processing import add_catalog, clean_events, load_issues, weekly_demand

    if args.bundle_issues:
        source = spark.read.parquet((output / f"{ISSUES}.parquet").resolve().as_uri()).withColumnRenamed(
            "issue_date", "event_date").withColumnRenamed("material_name", "issue_material_name")
    else:
        source = load_issues(spark, args.issues)
    if args.issue_types:
        if "document_type" not in source.columns:
            raise ValueError("Cần cột document_type để lọc loại chứng từ xuất kho.")
        source = source.where(F.upper("document_type").isin(*args.issue_types))
    if "data_source" in source.columns and source.where(
        F.lower("data_source").rlike("synthetic|demo|mô phỏng")
    ).limit(1).count():
        raise ValueError("--clean-data chỉ nhận lịch sử xuất kho thật. Tệp này có dòng được gắn nhãn mô phỏng.")
    valid, rejected = clean_events(source)
    if valid.groupBy("issue_id").count().where("count > 1").limit(1).count():
        raise ValueError("Có issue_id trùng với nội dung khác nhau.")
    catalog = spark.read.parquet((output / "danh_muc_vat_tu.parquet").resolve().as_uri())
    bom = spark.read.parquet((output / "bom_phat_hanh.parquet").resolve().as_uri())
    labels = bom.where("material_id IS NOT NULL AND unit IS NOT NULL").groupBy(
        "material_id", "unit"
    ).agg(F.min("source_material_group").alias("material_group"),
          F.min("material_name").alias("source_material_name"))
    catalog = catalog.select("material_id", "unit", "material_name").distinct().join(
        labels.select("material_id", "unit", "material_group"), ["material_id", "unit"], "left"
    )
    valid = valid.join(labels.select("material_id", "unit", "source_material_name",
                                     F.col("material_group").alias("source_group")),
                       ["material_id", "unit"], "left")
    if "issue_material_name" in valid.columns:
        valid = valid.withColumn("source_material_name", F.coalesce("source_material_name", "issue_material_name"))
    events = add_catalog(valid, catalog).cache()
    try:
        bounds = events.agg(F.min("event_date").alias("first"), F.max("event_date").alias("last")).first()
        if not bounds.first:
            raise ValueError("Không có giao dịch xuất kho hợp lệ.")
        start = args.observed_from or bounds.first
        end = args.observed_through or bounds.last
        if start > bounds.first or end < bounds.last:
            raise ValueError("Khoảng quan sát phải chứa các ngày xuất kho hợp lệ.")
        weekly = weekly_demand(spark, events, start, end).orderBy("material_id", "unit", "week").toArrow()
        pq.write_table(weekly, output / "weekly_demand.parquet", compression="snappy")
        pq.write_table(events.toArrow(), output / "demand_events.parquet", compression="snappy")
        rejected_count = rejected.count()
        if rejected_count:
            pq.write_table(rejected.toArrow(), output / "rejected_events.parquet", compression="snappy")
        metadata = build_forecasts(pd.read_parquet(output / "weekly_demand.parquet"), end, args.horizon, output)
        return metadata | {
            "source": "issues", "forecast_ready": True,
            "forecast_from_bundle": args.bundle_issues, "issue_types": args.issue_types,
            "source_first": str(bounds.first), "source_last": str(bounds.last),
            "observed_from": str(start), "observed_through": str(end),
            "events": events.count(), "rejected_events": rejected_count,
        }
    finally:
        events.unpersist()
