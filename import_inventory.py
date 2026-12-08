from __future__ import annotations

import argparse
import csv
import math
import re
import tempfile
import unicodedata
from datetime import date
from pathlib import Path

import xlrd

from drive_dataset import INVENTORY, MANIFEST


HEADERS = ("Mã số", "Tên mặt hàng", "Đvt", "Tồn kho", "WarehouseCode")
FIELDS = ("material_id", "material_name", "unit", "warehouse_id", "stock_quantity", "stock_date",
          "source_file", "source_sheet", "source_row")
DASHES = str.maketrans("‐‑‒–—−", "------")
UNITS = {"m3": "M3", "m2": "M2", "md": "Md", "kg": "Kg", "ea": "Ea"}


def clean_text(raw):
    return " ".join(unicodedata.normalize("NFC", str(raw)).split())


def clean_code(raw):
    return re.sub(r"[\s\u200b\ufeff]+", "", clean_text(raw).translate(DASHES).upper())


def read_inventory(path, stock_date=None):
    records = []
    keys = {}
    skipped = 0
    with xlrd.open_workbook(filename=path) as workbook:
        matching = [sheet for sheet in workbook.sheets() if sheet.nrows >= 2 and sheet.ncols >= 5
                    and tuple(clean_text(v).casefold() for v in sheet.row_values(0, 0, 5))
                    == tuple(label.casefold() for label in HEADERS)
                    and clean_text(sheet.cell_value(1, 3)).casefold() == "số lượng"]
        if len(matching) != 1:
            raise ValueError("Cần đúng một sheet có tiêu đề báo cáo tồn kho và dòng phụ Số lượng.")
        sheet, = matching
        for index in range(2, sheet.nrows):
            material, name, raw_unit, quantity, warehouse = sheet.row(index)[:5]
            if all(not clean_text(cell.value) for cell in (material, raw_unit, warehouse)):
                # The report includes group subtotals with a label and an amount only.
                skipped += bool(clean_text(name.value) or clean_text(quantity.value))
                continue
            source_row = index + 1
            material_id = clean_code(material.value)
            warehouse_id = clean_code(warehouse.value)
            unit = unicodedata.normalize("NFKC", clean_text(raw_unit.value)).casefold()
            unit = UNITS.get(unit, unit.capitalize())
            if not (material_id and unit and warehouse_id and clean_text(name.value)
                    and material.ctype == warehouse.ctype == xlrd.XL_CELL_TEXT
                    and quantity.ctype == xlrd.XL_CELL_NUMBER and math.isfinite(quantity.value)):
                raise ValueError(f"{sheet.name}, dòng {source_row}: thiếu mã, tên, đơn vị, kho hoặc số lượng hợp lệ.")
            key = (material_id, unit, warehouse_id)
            if key in keys:
                raise ValueError(f"{sheet.name}: trùng khóa mã vật tư, đơn vị, kho ở dòng {keys[key]} và {source_row}.")
            keys[key] = source_row
            records.append(dict(zip(FIELDS, (material_id, clean_text(name.value), unit, warehouse_id,
                                           quantity.value, stock_date, path.name, sheet.name, source_row), strict=True)))
    if not records:
        raise ValueError("Báo cáo không có dòng tồn kho chi tiết.")
    return records, skipped


def main():
    parser = argparse.ArgumentParser(description="Nhập báo cáo tồn kho Excel .xls vào bộ dữ liệu sạch.")
    parser.add_argument("--input", type=Path, required=True, help="Báo cáo .xls, có thể nằm trong thư mục đồng bộ Drive")
    parser.add_argument("--clean-data", type=Path, default=Path(__file__).resolve().parent.parent / "Du_lieu_sach")
    parser.add_argument("--stock-date", type=date.fromisoformat, help="Ngày chốt đã xác nhận, YYYY-MM-DD")
    args = parser.parse_args()
    if not (args.clean_data / MANIFEST).is_file():
        parser.error("--clean-data phải trỏ đến bộ dữ liệu Drive đã làm sạch có manifest.")
    try:
        rows, skipped = read_inventory(args.input, args.stock_date)
        with tempfile.TemporaryDirectory(dir=args.clean_data, prefix=".inventory-") as temporary:
            staged = Path(temporary) / f"{INVENTORY}.csv"
            with staged.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            staged.replace(args.clean_data / staged.name)
    except (OSError, ValueError, xlrd.XLRDError) as error:
        parser.error(str(error))
    print(f"Đã nhập {len(rows):,} dòng tồn, bỏ {skipped:,} dòng tổng nhóm.")


if __name__ == "__main__":
    main()
