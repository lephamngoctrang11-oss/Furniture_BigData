from __future__ import annotations

import os
import shutil
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

ROOT = Path(__file__).resolve().parent


def spark_session(master):
    java_home = os.environ.get("JAVA_HOME")
    java_name = "java.exe" if os.name == "nt" else "java"
    if not java_home or not (Path(java_home) / "bin" / java_name).is_file():
        java = shutil.which(java_name)
        if not java:
            raise RuntimeError("Cần JDK 17+ và JAVA_HOME hoặc java trên PATH.")
        os.environ["JAVA_HOME"] = str(Path(java).resolve().parent.parent)
    if os.name == "nt":
        scratch = ROOT / ".spark-tmp"
        scratch.mkdir(exist_ok=True)
        os.environ["TEMP"] = os.environ["TMP"] = str(scratch)
        tempfile.tempdir = str(scratch)
        os.environ.setdefault("SPARK_LOCAL_DIRS", str(scratch))
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    builder = SparkSession.builder.appName("FurnitureBigData").master(master)
    builder = builder.config("spark.sql.shuffle.partitions", "8")
    if master.startswith("local"):
        builder = builder.config("spark.driver.bindAddress", "127.0.0.1")
        builder = builder.config("spark.driver.host", "127.0.0.1")
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_csv(spark, path, columns, optional=(), preserve=()):
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = spark.read.options(header=True, encoding="UTF-8", mode="FAILFAST", multiLine=True).csv(
        path.resolve().as_uri()
    )
    missing = columns.keys() - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} thiếu cột: {', '.join(sorted(missing))}")
    return frame.select(
        *(F.trim(F.col(source)).alias(target) for source, target in columns.items()),
        *(F.col(source).alias(f"{target}_raw") for source, target in columns.items() if target in preserve),
        *(F.trim(F.col(name)).alias(name) for name in optional if name in frame.columns),
    )


def identifier(column):
    return F.upper(F.regexp_replace(F.trim(F.col(column)), r"\s+", ""))


def psx_key(column):
    hyphens = F.regexp_replace(F.col(column), r"[‐‑‒–—−]", "-")
    return F.upper(F.regexp_replace(hyphens, r"[\s\p{Z}\u200B\uFEFF]+", ""))


def load_bom(spark, folder, catalog_path=None):
    if catalog_path is None:
        expanded = folder / "Danh_Muc_Vat_Tu_Chuan_800.csv"
        catalog_path = expanded if expanded.is_file() else folder / "Danh_Muc_Vat_Tu.csv"
    materials = read_csv(spark, catalog_path, {
        "Ma_Vat_Tu": "material_id", "Ten_Vat_Tu": "material_name",
        "Nhom_Vat_Tu": "material_group", "Don_Vi_Tinh": "unit",
        "Quy_Cach": "specification", "Nha_Cung_Cap_Mac_Dinh": "supplier",
    }).withColumn("material_id", identifier("material_id")).dropDuplicates()
    work = read_csv(spark, folder / "Danh_Muc_Hang_Muc_PSX_500_Dong.csv", {
        "Ma_Hang_Muc": "item_id", "Ma_PSX": "psx_id", "Ma_Nha_May": "factory_id",
        "Ten_Hang_Muc": "item_name", "So_Luong_Dat": "ordered_quantity",
    }, preserve=("psx_id",)).withColumn("psx_id", psx_key("psx_id_raw")).withColumn(
        "ordered_quantity", F.expr("try_cast(ordered_quantity as double)")
    ).dropDuplicates()
    bom = read_csv(spark, folder / "du_lieu_bom_1200_dong.csv", {
        "SốĐH": "order_id", "Mã PSX": "psx_id", "Tên sản phẩm": "product_name",
        "Code VT": "material_id", "Tên VT": "source_material_name",
        "Nhóm VT": "source_group", "ĐVT chiết tính": "unit", "GC/VT": "supply_type",
        "Ngày đưa dữ liệu vào": "event_date", "Tổng định mức": "quantity",
        "Định mức": "quantity_per_product", "KL PSX": "production_quantity",
        "Version": "version",
    }, preserve=("psx_id",)).withColumn("psx_id", psx_key("psx_id_raw")).dropDuplicates()
    for column in ("quantity_per_product", "production_quantity"):
        bom = bom.withColumn(column, F.expr(f"try_cast({column} as double)"))
    candidates = work.where(F.col("psx_id") != "").select("psx_id", "item_id", "item_name").distinct().groupBy("psx_id").agg(
        F.count("*").alias("candidate_count"),
        F.min("item_id").alias("candidate_item_id"),
        F.min("item_name").alias("candidate_item_name"),
    )
    raw = work.where(F.length(F.trim("psx_id_raw")) > 0).select(
        "psx_id_raw", "item_id", "item_name"
    ).distinct().groupBy("psx_id_raw").count().withColumnRenamed("count", "raw_candidate_count")
    links = bom.select("order_id", "psx_id_raw", "psx_id").distinct().join(
        raw, "psx_id_raw", "left"
    ).join(candidates, "psx_id", "left")
    links = links.fillna({"candidate_count": 0, "raw_candidate_count": 0}).select(
        "order_id", "psx_id_raw", "psx_id", "raw_candidate_count", "candidate_count",
        F.when(F.col("candidate_count") == 1, F.col("candidate_item_id")).alias("item_id"),
        F.when(F.col("candidate_count") == 1, F.col("candidate_item_name")).alias("item_name"),
        F.when(F.col("candidate_count") == 0, "unmatched")
        .when(F.col("candidate_count") == 1, "matched").otherwise("ambiguous").alias("status"),
        F.when(F.coalesce(F.length("psx_id"), F.lit(0)) == 0, "missing_psx")
        .when(F.col("candidate_count") == 0, "no_exact_candidate")
        .when(F.col("candidate_count") > 1, "multiple_items")
        .when(F.col("raw_candidate_count") != 1, "normalized_unique")
        .otherwise("raw_unique").alias("reason"),
    )
    return materials, work, bom, links


def load_issues(spark, path):
    return read_csv(spark, path, {
        "issue_id": "issue_id", "issue_date": "event_date", "material_id": "material_id",
        "unit": "unit", "quantity": "quantity",
    }, optional=("data_source", "order_line_id", "bom_record_number", "project_id", "warehouse_id", "psx_id",
                 "document_type")).dropDuplicates()


def order_plan(spark, path, bom):
    keys = ["order_id", "psx_id", "product_name"]
    orders = read_csv(spark, path, {name: name for name in (
        "order_line_id", "order_id", "psx_id", "item_id", "product_name",
        "order_date", "planned_production_date", "ordered_quantity", "status",
    )}, optional=("data_source",)).dropDuplicates().withColumn("psx_id", psx_key("psx_id"))
    for name, data_type in (("order_date", "date"), ("planned_production_date", "date"),
                            ("ordered_quantity", "decimal(18, 4)")):
        orders = orders.withColumn(name, F.expr(f"try_cast({name} as {data_type})"))
    invalid = (
        F.col("order_line_id").isNull() | (F.col("order_line_id") == "")
        | F.col("order_id").isNull() | (F.col("order_id") == "")
        | F.col("order_date").isNull() | F.col("planned_production_date").isNull()
        | (F.col("planned_production_date") < F.col("order_date"))
        | F.col("ordered_quantity").isNull() | (F.col("ordered_quantity") <= 0)
    )
    if orders.where(invalid).limit(1).count() or orders.groupBy("order_line_id").count().where(
        "count > 1"
    ).limit(1).count():
        raise ValueError("Đơn hàng có ngày, số lượng hoặc mã dòng không hợp lệ.")

    lines = clean_events(bom)[0].withColumn(
        "rate", F.col("quantity_per_product").cast("decimal(18, 6)")
    ).where(F.col("rate") > 0).groupBy(*keys, "material_id", "unit", "supply_type").agg(
        F.sum("rate").alias("quantity_per_product")
    )
    # A BOM key shared by several order lines needs a finer-grained identifier.
    counts = orders.groupBy(*keys).count().withColumnRenamed("count", "order_key_count")
    matches = lines.select(*keys).distinct().withColumn("has_bom", F.lit(True))
    orders = orders.join(counts, keys, "left").join(matches, keys, "left").withColumn(
        "bom_status", F.when(F.col("order_key_count") > 1, "ambiguous")
        .when(F.col("has_bom"), "matched").otherwise("unmatched")
    ).drop("order_key_count", "has_bom")
    details = orders.where("bom_status = 'matched'").join(lines, keys, "inner").withColumn(
        "week", F.trunc("planned_production_date", "week")
    ).withColumn("planned_quantity", F.col("ordered_quantity") * F.col("quantity_per_product"))
    return orders, summarize_plan(details)


def summarize_plan(details):
    return details.where(F.col("status").isin("confirmed", "waiting_material", "in_production")).groupBy(
        "week", "material_id", "unit", "supply_type"
    ).agg(F.sum("planned_quantity").alias("planned_quantity"),
          F.countDistinct("order_line_id").alias("order_lines"))


def verified_psx_plan(spark, path, work, bom):
    """Apply only a supplied crosswalk linking an item to one exact BOM product."""
    target = ["psx_id", "item_id"]
    source = ["bom_order_id", "bom_psx_id", "bom_product_name"]
    mapping = read_csv(spark, path, {name: name for name in (
        *target, *source, "planned_production_date", "status",
    )}).dropDuplicates().withColumn("psx_id", psx_key("psx_id")).withColumn(
        "bom_psx_id", psx_key("bom_psx_id")
    ).withColumn("planned_production_date", F.expr("try_cast(planned_production_date as date)"))
    invalid = F.col("planned_production_date").isNull() | ~F.coalesce(
        F.col("status").isin("confirmed", "waiting_material", "in_production", "completed", "cancelled"),
        F.lit(False),
    )
    for name in target + source:
        invalid = invalid | (F.coalesce(F.length(name), F.lit(0)) == 0)
    counts = mapping.groupBy(*target).count().withColumnRenamed("count", "target_count")
    keys = mapping.groupBy(*source).count().withColumnRenamed("count", "source_count")
    work_keys = work.select(*target, "ordered_quantity").distinct().groupBy(*target).agg(
        F.count("*").alias("work_count"), F.min("ordered_quantity").alias("ordered_quantity"),
    )
    lines = clean_events(bom)[0].select(
        F.col("order_id").alias(source[0]), F.col("psx_id").alias(source[1]),
        F.col("product_name").alias(source[2]), "material_id", "unit", "supply_type", "version",
        F.expr("try_cast(quantity_per_product as decimal(18, 6))").alias("rate"),
    ).where("rate > 0")
    bom_keys = lines.groupBy(*source).agg(
        F.countDistinct(F.coalesce("version", F.lit(""))).alias("bom_versions")
    )
    audit = mapping.join(counts, target, "left").join(keys, source, "left").join(
        work_keys, target, "left"
    ).join(bom_keys, source, "left").withColumn(
        "bom_status", F.when(invalid, "invalid_schedule")
        .when((F.col("target_count") > 1) | (F.col("source_count") > 1), "ambiguous_mapping")
        .when(F.col("work_count").isNull(), "psx_item_not_found")
        .when(F.col("work_count") > 1, "ambiguous_psx_quantity")
        .when(F.col("ordered_quantity").isNull() | (F.col("ordered_quantity") <= 0), "invalid_psx_quantity")
        .when(F.col("bom_versions").isNull(), "bom_product_not_found")
        .when(F.col("bom_versions") > 1, "ambiguous_bom_version")
        .otherwise("matched")
    )
    detail = audit.where("bom_status = 'matched'").join(lines, source).withColumn(
        "week", F.trunc("planned_production_date", "week")
    ).withColumn("planned_quantity", F.col("ordered_quantity").cast("decimal(18, 4)") * F.col("rate")).withColumn(
        "order_line_id", F.struct(*target)
    )
    return audit, summarize_plan(detail)


def clean_events(frame):
    prepared = frame.withColumn("material_id", identifier("material_id")).withColumn(
        "unit", F.initcap(F.lower("unit"))
    ).withColumn("event_date", F.expr("try_cast(event_date as date)")).withColumn(
        "quantity", F.expr("try_cast(quantity as decimal(22, 6))")
    )
    valid = (
        (F.length("material_id") > 0) & (F.length("unit") > 0)
        & F.col("event_date").isNotNull() & (F.col("quantity") > 0)
    )
    if "issue_id" in frame.columns:
        valid = valid & (F.length("issue_id") > 0)
    valid = F.coalesce(valid, F.lit(False))
    return prepared.where(valid), prepared.where(~valid)


def add_catalog(events, materials):
    # Conflicting catalog entries cannot multiply demand rows.
    catalog = materials.withColumn("unit", F.initcap(F.lower("unit"))).groupBy(
        "material_id", "unit"
    ).agg(
        F.count("*").alias("catalog_rows"),
        F.min("material_name").alias("material_name"),
        F.min("material_group").alias("material_group"),
    )
    events = events.join(catalog, ["material_id", "unit"], "left")
    unique = F.col("catalog_rows") == 1
    for field in ("material_name", "material_group"):
        fallback = "source_" + field.removeprefix("material_")
        if fallback in events.columns:
            events = events.withColumn(field, F.coalesce(F.when(unique, F.col(field)), F.col(fallback)))
        else:
            events = events.withColumn(field, F.when(unique, F.col(field)))
    return events.withColumn("catalog_match", F.coalesce(unique, F.lit(False))).drop("catalog_rows")


def weekly_demand(spark, events, observed_from, observed_through):
    first = observed_from + timedelta(days=(-observed_from.weekday()) % 7)
    last = observed_through - timedelta(days=(observed_through.weekday() + 1) % 7 + 6)
    if last < first:
        raise ValueError("Khoảng quan sát phải bao gồm ít nhất một tuần đầy đủ từ thứ Hai đến Chủ nhật.")
    events.createOrReplaceTempView("demand_events")
    weekly = spark.sql(f"""
        WITH totals AS (
            SELECT material_id, unit, trunc(event_date, 'WEEK') AS week,
                CAST(sum(quantity) AS DOUBLE) AS quantity
            FROM demand_events
            GROUP BY material_id, unit, trunc(event_date, 'WEEK')
        ), series AS (
            SELECT material_id, unit, greatest(min(week), DATE '{first}') AS first_week
            FROM totals
            WHERE week <= DATE '{last}'
            GROUP BY material_id, unit
        ), calendar AS (
            SELECT material_id, unit,
                explode(sequence(first_week, DATE '{last}', INTERVAL 7 DAYS)) AS week
            FROM series
        )
        SELECT calendar.material_id, calendar.unit, calendar.week, coalesce(totals.quantity, 0D) AS quantity,
            coalesce(labels.material_group, 'Chưa phân nhóm') AS material_group
        FROM calendar LEFT JOIN totals USING (material_id, unit, week)
        LEFT JOIN (
            SELECT material_id, unit, min(material_group) AS material_group
            FROM demand_events GROUP BY material_id, unit
        ) labels ON calendar.material_id = labels.material_id AND calendar.unit = labels.unit
    """)
    return weekly
