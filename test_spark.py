import tempfile
from decimal import Decimal
from pathlib import Path

from processing import ROOT, spark_session, verified_psx_plan


def main():
    spark = spark_session("local[2]")
    try:
        work = spark.sql("SELECT 'PSX-1' AS psx_id, 'HM1' AS item_id, 4.0D AS ordered_quantity")
        bom = spark.sql("""
            SELECT 'DH1' AS order_id, 'BOM-1' AS psx_id, 'Tu' AS product_name,
                'VT01' AS material_id, 'Tam' AS unit, 'VT' AS supply_type, 'v1' AS version,
                '2026-11-20' AS event_date, '10' AS quantity, 2.5D AS quantity_per_product
        """)
        with tempfile.TemporaryDirectory(dir=ROOT / ".spark-tmp" if (ROOT / ".spark-tmp").is_dir() else None) as temp:
            path = Path(temp) / "psx_schedule.csv"
            path.write_text(
                "psx_id,item_id,bom_order_id,bom_psx_id,bom_product_name,planned_production_date,status\n"
                "psx – 1,HM1,DH1,BOM-1,Tu,2026-11-25,confirmed\n"
                "PSX-2,HM2,DH2,BOM-2,Tu,2026-11-25,confirmed\n",
                encoding="utf-8",
            )
            audit, plan = verified_psx_plan(spark, path, work, bom)
            assert {r.bom_status for r in audit.collect()} == {"matched", "psx_item_not_found"}
            groups = plan.collect()
            assert len(groups) == 1 and groups[0].planned_quantity == Decimal("10")
            assert str(groups[0].week) == "2026-11-23"
    finally:
        spark.stop()
    print("Spark and verified PSX schedule: OK.")


if __name__ == "__main__":
    main()
