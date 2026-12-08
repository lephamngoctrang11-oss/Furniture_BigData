from __future__ import annotations

import argparse
import csv
import tempfile
import unicodedata
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from openpyxl import load_workbook

from drive_dataset import ISSUES, MANIFEST
from import_inventory import DASHES, UNITS, clean_code, clean_text


HEADERS = ("Chứng từ", "", "", "Vật tư", "Vật tư", "Đvt", "Kho", "Số lượng", "Công trình", "")
SUBHEADERS = ("Mã", "Ngày", "Số", "", "", "", "", "", "Mã", "Tên")
FIELDS = ("issue_id", "document_type", "document_number", "issue_date", "material_id", "material_name", "unit",
          "warehouse_id", "quantity", "project_id", "project_name", "project_key", "duplicate_candidate",
          "source_file", "source_sheet", "source_row", "data_source")


def text(value):
    return clean_text(value) if value is not None else ""


def read_issues(path):
    book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    try:
        found = []
        for sheet in book.worksheets:
            first, second = sheet.iter_rows(max_row=2, max_col=10, values_only=True)
            if tuple(map(text, first)) == HEADERS and tuple(map(text, second)) == SUBHEADERS:
                found.append(sheet)
        if len(found) != 1:
            raise ValueError("Cần đúng một sheet có hai dòng tiêu đề của bảng kê phiếu xuất.")
        sheet, = found
        records = []
        skipped = 0
        for source_row, row in enumerate(sheet.iter_rows(min_row=3, max_col=10, values_only=True), start=3):
            kind, issued, document, item, name, raw_unit, warehouse, raw_quantity, project, project_name = row
            if not any(text(v) for v in row):
                continue
            if text(kind).casefold().startswith("ngày:") and not any(text(v) for v in row[1:]):
                skipped += 1
                continue
            if isinstance(issued, datetime):
                issued = issued.date()
            try:
                quantity = Decimal(text(raw_quantity).replace(",", "."))
            except InvalidOperation:
                raise ValueError(f"Dòng {source_row}: số lượng xuất không hợp lệ.") from None
            if not (text(kind) and text(item) and text(document) and text(raw_unit) and isinstance(issued, date)
                    and quantity.is_finite()):
                raise ValueError(f"Dòng {source_row}: thiếu loại chứng từ, số phiếu, mã vật tư, đơn vị, ngày hoặc số lượng.")
            uom = unicodedata.normalize("NFKC", text(raw_unit)).casefold()
            detail = (clean_code(kind), clean_code(document), issued, clean_code(item), text(name),
                      UNITS.get(uom, uom.capitalize()), clean_code(warehouse) if text(warehouse) else "", quantity,
                      clean_code(project) if text(project) else "", text(project_name))
            records.append((source_row, detail))
        if not records:
            raise ValueError("Bảng kê không có dòng chi tiết.")
        instances = Counter(detail for _, detail in records)
        rows = []
        for source_row, detail in records:
            project_key = detail[-1].translate(DASHES).casefold()
            values = (f"{sheet.title}:{source_row}", *detail, project_key, instances[detail] > 1,
                      path.name, sheet.title, source_row, "erp_dispatch")
            rows.append(dict(zip(FIELDS, values, strict=True)))
        return rows, skipped
    finally:
        book.close()


def main():
    parser = argparse.ArgumentParser(description="Chuẩn hóa bảng kê phiếu xuất Excel vào bộ dữ liệu Drive.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--clean-data", type=Path, default=Path(__file__).resolve().parent.parent / "Du_lieu_sach")
    args = parser.parse_args()
    if not (args.clean_data / MANIFEST).is_file():
        parser.error("--clean-data phải trỏ đến bộ dữ liệu sạch có manifest.")
    try:
        rows, skipped = read_issues(args.input)
        with tempfile.TemporaryDirectory(dir=args.clean_data, prefix=".issues-") as temporary:
            staged = Path(temporary) / f"{ISSUES}.csv"
            with staged.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            staged.replace(args.clean_data / staged.name)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Đã nhập {len(rows):,} dòng chứng từ, bỏ {skipped:,} dòng phân cách ngày.")
    print(dict(sorted(Counter(row["document_type"] for row in rows).items())))


if __name__ == "__main__":
    main()
