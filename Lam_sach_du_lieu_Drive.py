from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook

SOURCES = {
    "bom_chiet_tinh_2.xlsm": ("CHIẾT TÍNH", "BOM"),
    "bom_chiet_tinh.xlsm": ("CHIẾT TÍNH", "BOM"),
    "kht_tracking.xlsx": ("ĐH", "TRACKING PSX"),
    "kht.xlsx": ("KHGH",),
    "theo_doi_vat_tu.xlsx": ("VẬT TƯ", "List NVL"),
}
DASHES = str.maketrans("‐‑‒–—−", "------")
ERRORS = {"#REF!", "#VALUE!", "#DIV/0!", "#N/A", "#NAME?", "#NUM!", "#NULL!"}
UNITS = {"m3": "M3", "m2": "M2", "md": "Md", "kg": "Kg", "ea": "Ea"}


def text(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return " ".join(unicodedata.normalize("NFC", str(value if value is not None else "")).split())


def value(value):
    cleaned = text(value)
    return "" if cleaned in ERRORS or cleaned in {"-", "–", "—"} else cleaned


def plain(raw):
    return "".join(c for c in unicodedata.normalize("NFD", value(raw).casefold()) if not unicodedata.combining(c)).replace("đ", "d")


def code(raw):
    return re.sub(r"[\s\u200b\ufeff]+", "", value(raw).translate(DASHES).upper())


def order(raw):
    key = code(raw)
    return key.zfill(2) if key.isascii() and key.isdigit() else key


def unit(raw):
    cleaned = unicodedata.normalize("NFKC", value(raw)).casefold()
    return UNITS.get(cleaned, cleaned.capitalize())


def quantity(raw):
    s = value(raw).replace(" ", "")
    if not s:
        return None
    if "," in s and "." in s:
        s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
    elif "," in s:
        if s.count(",") != 1 or (s.split(",")[0] not in {"0", "-0"} and len(s.split(",")[1]) == 3):
            return None
        s = s.replace(",", ".")
    try:
        number = Decimal(s)
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def day(raw):
    if isinstance(raw, datetime):
        return raw.date().isoformat() if raw.year >= 2020 else ""
    if isinstance(raw, date):
        return raw.isoformat() if raw.year >= 2020 else ""
    s = value(raw)
    formats = ["%Y-%m-%d", "%d-%m-%Y", "%d-%m-%y"]
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", s):
        a, b, _ = (int(part) for part in s.split("/"))
        if a > 12 or b > 12 or a == b:
            formats += ["%d/%m/%Y", "%d/%m/%y"] if a > 12 or a == b else ["%m/%d/%Y", "%m/%d/%y"]
    for fmt in formats:
        try:
            d = datetime.strptime(s, fmt).date()
            if d.year >= 2020:
                return d.isoformat()
        except ValueError:
            pass
    return ""


def proj(raw):
    return value(raw).translate(DASHES).casefold()


def provenance(filename, sheet, row):
    return {"source_file": filename, "source_sheet": sheet, "source_row": row,
            "source_line_id": f"{filename}:{sheet}:{row}"}


def load_inputs(source):
    records = {}
    manifest = {}
    archive = ZipFile(source) if source.is_file() else None
    try:
        if archive:
            paths = {}
            for member in archive.infolist():
                name = Path(member.filename).name
                if name in SOURCES:
                    if name in paths:
                        raise ValueError(f"Tên file lặp trong ZIP: {name}")
                    paths[name] = member
        for name, tabs in SOURCES.items():
            path = source / name
            document = archive.read(paths[name]) if archive else path.read_bytes()
            manifest[name] = {
                "sha256": hashlib.sha256(document).hexdigest(), "bytes": len(document), "sheets": list(tabs),
            }
            if not archive:
                manifest[name]["modified_local"] = datetime.fromtimestamp(path.stat().st_mtime).isoformat()
            with io.BytesIO(document) as stream:
                book = load_workbook(stream, read_only=True, data_only=True, keep_links=False)
                try:
                    for tab in tabs:
                        records[name, tab] = list(book[tab].iter_rows(values_only=True))
                finally:
                    book.close()
            print(f"Read {name}", flush=True)
    finally:
        if archive:
            archive.close()
    return records, manifest


def clean(data, out):
    quality = []
    tables = {}
    skips = Counter()

    def flag(rec, field, reason, raw=None):
        quality.append({key: rec[key] for key in ("source_file", "source_sheet", "source_row", "source_line_id")}
                       | {"field": field, "reason": reason, "raw_value": text(raw)})

    def parsed_quantity(rec, field, raw):
        result = quantity(raw)
        if result is None and (value(raw) or text(raw) in ERRORS):
            flag(rec, field, "invalid_quantity", raw)
        return result

    def parsed_date(rec, field, raw):
        result = day(raw)
        if not result and (value(raw) or text(raw) in ERRORS):
            flag(rec, field, "date_needs_confirmation", raw)
        return result

    def scope(project, order_id):
        return {"project_name": value(project), "project_key": proj(project),
                "order_id": order(order_id), "order_id_raw": text(order_id)}

    def raw_rows(name, tab, header, checkpoints, key_indexes):
        rows = data[name, tab]
        for col, expected in checkpoints.items():
            if text(rows[header - 1][col]) != expected:
                raise ValueError(f"Tiêu đề thay đổi: {name}, {tab}, cột {col + 1}, cần {expected!r}")
        for rownum, row in enumerate(rows[header:], header + 1):
            if not any(text(row[i]) for i in key_indexes):
                if any(x is not None for x in row):
                    skips[f"{name}:{tab}"] += 1
                continue
            yield provenance(name, tab, rownum), row

    purchase = "theo_doi_vat_tu.xlsx"
    materials = []
    material_units = defaultdict(set)
    for ref, r in raw_rows(purchase, "List NVL", 1, {2: "Mã VT", 4: "ĐVT"}, (2, 3)):
        rec = ref | {"material_id": code(r[2]), "material_name": value(r[3]), "unit": unit(r[4]),
                     "unit_raw": text(r[4])}
        materials.append(rec)
        if rec["material_id"] and rec["unit"]:
            material_units[rec["material_id"]].add(rec["unit"])
    tables["danh_muc_vat_tu"] = materials
    for r in materials:
        if not r["material_id"]:
            flag(r, "material_id", "missing_material_code")
        elif len(material_units[r["material_id"]]) > 1:
            flag(r, "unit", "master_unit_conflict", r["unit_raw"])

    def material(rec, raw_code, name, raw_unit):
        code_id, uom = code(raw_code), unit(raw_unit)
        internal = plain(raw_code) == "nm lam"
        choices = material_units.get(code_id, set())
        origin = "source" if uom else "missing"
        if not uom and len(choices) == 1 and not internal:
            uom, = choices
            origin = "master"
        conflict = bool(uom and choices and uom not in choices)
        rec.update(material_id="" if internal else code_id, material_code_raw=text(raw_code),
                   material_name=value(name), unit=uom, unit_raw=text(raw_unit), unit_source=origin,
                   unit_conflicts_with_master=conflict, factory_made=internal)
        if internal:
            return
        if not code_id:
            flag(rec, "material_id", "missing_material_code", raw_code)
        if not uom:
            flag(rec, "unit", "missing_unit", raw_unit)
        if conflict:
            flag(rec, "unit", "unit_differs_from_master", raw_unit)
        if code_id and code_id not in material_units:
            flag(rec, "material_id", "code_without_unit_in_master", raw_code)

    psx = []
    tracking = "kht_tracking.xlsx"
    for ref, r in raw_rows(tracking, "ĐH", 1, {4:"Mã PSX", 9:"Mã NM"}, (1, 4, 9, 10)):
        rec = ref | scope(r[1], r[2])
        status = plain(r[8])
        state = {"0": "normal", "huy": "cancelled", "os": "outsourced",
                 "goi": "pillow_only", "psx gop": "group_member"}.get(status, "unspecified" if not status else "review")
        rec.update(psx_group_id=code(r[4]), psx_member_id=code(r[9]), item_id=code(r[10]),
                   group_raw=text(r[4]), member_raw=text(r[9]), psx_name=value(r[5]), item_name=value(r[11]),
                   psx_date=parsed_date(rec, "psx_date", r[3]), psx_date_raw=text(r[3]),
                   psx_quantity=parsed_quantity(rec, "psx_quantity", r[6]), psx_quantity_raw=text(r[6]),
                   boq_quantity=parsed_quantity(rec, "boq_quantity", r[13]), boq_unit=unit(r[12]),
                   status=state, status_raw=text(r[8]), remark=value(r[7]))
        if not rec["project_key"] or not rec["psx_member_id"]:
            flag(rec, "psx_member_id", "missing_project_or_member")
        if state == "review":
            flag(rec, "status", "unmapped_psx_status", r[8])
        psx.append(rec)
    tables["psx_hang_muc"] = psx

    tracking_rows = []
    for ref, r in raw_rows(tracking, "TRACKING PSX", 3, {4:"Mã PSX", 6:"SL PSX"}, (1, 4, 5)):
        rec = ref | scope(r[1], r[2])
        rec.update(psx_id=code(r[4]), psx_name=value(r[5]), psx_date=parsed_date(rec,"psx_date",r[3]),
                   psx_date_raw=text(r[3]), psx_quantity=parsed_quantity(rec,"psx_quantity",r[6]), remark=value(r[7]))
        tracking_rows.append(rec)
    tables["tracking_psx"] = tracking_rows

    progress, progress_links = [], []
    for ref, r in raw_rows("kht.xlsx", "KHGH", 1, {5:"Mã NM", 15:"Tình trạng GH"}, (0, 1, 5, 6, 8)):
        rec = ref | scope(r[1], r[2])
        priority = re.match(r"^\s*(?:uu tien|u u tien|ut)\s*(\d+)\b", plain(r[22]))
        rec.update(boq_id=code(r[0]), psx_code_raw=str(r[5] or "").strip(), psx_date_raw=text(r[3]),
                   psx_name=value(r[6]), item_description=value(r[8]), item_unit=unit(r[10]),
                   psx_quantity=parsed_quantity(rec,"psx_quantity",r[7]),
                   item_quantity=parsed_quantity(rec,"item_quantity",r[9]),
                   delivery_status=value(r[15]), priority_raw=text(r[22]),
                   priority=int(priority[1]) if priority else None,
                   delivery_plan_raw=text(r[21]), delivery_plan_date=parsed_date(rec,"delivery_plan_date",r[21]),
                   estimate_status_raw=text(r[25]), bom_status_raw=text(r[26]),
                   material_note=value(r[27]), outsourcing_note=value(r[28]), psx_remark=value(r[4]))
        progress.append(rec)
        for key in dict.fromkeys(code(v) for v in rec["psx_code_raw"].splitlines() if code(v)):
            progress_links.append(ref | {"project_key":rec["project_key"], "order_id":rec["order_id"],
                                         "psx_code":key})
    tables["tien_do_san_xuat"] = progress
    tables["tien_do_lien_ket_psx"] = progress_links

    estimate, bom = [], []
    stage_keys = {}
    exact_rows = defaultdict(Counter)
    for filename in ("bom_chiet_tinh.xlsm","bom_chiet_tinh_2.xlsm"):
        for tab, target in (("CHIẾT TÍNH",estimate),("BOM",bom)):
            is_estimate = tab == "CHIẾT TÍNH"
            offset = int(is_estimate)
            for ref, r in raw_rows(filename, tab, 1, {3+offset:"Mã PSX",7+offset:"Code VT"}, (1,3+offset,7+offset)):
                rec = ref | scope(r[1], r[2])
                material(rec, r[7+offset], r[6+offset], r[8+offset])
                rec.update(psx_group_id=code(r[3+offset]), psx_member_id=code(r[3]) if is_estimate else "",
                           psx_group_raw=text(r[3+offset]), psx_member_raw=text(r[3]) if is_estimate else "",
                           product_name=value(r[4+offset]), source_material_group=value(r[0]),
                           rate=parsed_quantity(rec,"rate",r[10+offset]),
                           psx_quantity=parsed_quantity(rec,"psx_quantity",r[11+offset]),
                           total_quantity=parsed_quantity(rec,"total_quantity",r[12+offset]),
                           entry_date=parsed_date(rec,"entry_date",r[13+offset]),
                           entry_date_raw=text(r[13+offset]), version=value(r[14]) if not is_estimate else "",
                           reference_cell_raw=text(r[9+offset]))
                if not rec["project_key"] or not rec["order_id"] or not rec["psx_group_id"]:
                    flag(rec,"psx_group_id","missing_project_order_or_group")
                if rec["reference_cell_raw"] in ERRORS:
                    flag(rec,"reference_cell_raw","excel_reference_error",rec["reference_cell_raw"])
                if rec["total_quantity"] is None:
                    flag(rec,"total_quantity","missing_total",r[12+offset])
                rec["eligible_for_review_totals"] = bool(rec["material_id"] and rec["unit"]
                    and rec["project_key"] and rec["order_id"] and rec["psx_group_id"]
                    and rec["total_quantity"] is not None and not rec["unit_conflicts_with_master"])
                doc_key = (tab, rec["project_key"],rec["order_id"],rec["psx_group_id"],rec["psx_member_id"])
                if all(doc_key[1:4]):
                    stage_keys.setdefault(doc_key, Counter())[filename] += 1
                exact_rows[tab, filename][tuple(text(v) for v in r[:15])] += 1
                target.append(rec)
    tables["chiet_tinh_thanh_vien"], tables["bom_phat_hanh"] = estimate, bom
    keys = ("project_key", "order_id", "psx_group_id")
    scope_counts = {}
    for name, rows in (("psx", psx), ("estimate", estimate), ("bom", bom)):
        scope_counts[name] = Counter(
            tuple(row[key] for key in keys) for row in rows
            if all(row[key] for key in keys)
        )
    tables["doi_chieu_khoa_psx"] = [
        dict(zip(keys, key, strict=True)) |
        {f"{name}_lines": counts[key] for name, counts in scope_counts.items()}
        for key in sorted(set().union(*scope_counts.values()))
    ]
    overlap = [
        {"stage":k[0],"project_key":k[1],"order_id":k[2],"psx_group_id":k[3],"psx_member_id":k[4],
         "rows_file_1":c["bom_chiet_tinh.xlsm"],"rows_file_2":c["bom_chiet_tinh_2.xlsm"]}
        for k,c in stage_keys.items() if len(c)>1
    ]
    tables["ra_soat_psx_co_o_hai_file"] = overlap

    orders, receipts = [], []
    for ref, r in raw_rows(purchase, "VẬT TƯ", 1, {4:"Tên đơn hàng",10:"Mã Vật tư",24:"SL",44:"SL"}, (4,7,8,10,11)):
        rec = ref | scope(r[4],r[5])
        material(rec,r[10],r[11],r[13])
        rec.update(po_id=code(r[7]), request_id=code(r[8]), procurement_category=value(r[6]),
                   request_date=parsed_date(rec,"request_date",r[9]), need_date=parsed_date(rec,"need_date",r[20]),
                   need_date_raw=text(r[20]), supplier=value(r[21]), purchase_progress=value(r[45]),
                   requested_quantity=parsed_quantity(rec,"requested_quantity",r[15]),
                   to_buy_quantity=parsed_quantity(rec,"to_buy_quantity",r[16]),
                   stock_used_quantity=parsed_quantity(rec,"stock_used_quantity",r[17]),
                   received_reported=parsed_quantity(rec,"received_reported",r[18]),
                   pending_reported=parsed_quantity(rec,"pending_reported",r[19]))
        subtotal = Decimal(0)
        count = 0
        for slot, index in enumerate(range(23, 45, 2), 1):
            raw_date, raw_qty = r[index:index+2]
            received = parsed_quantity(rec,f"receipt_quantity_{slot}",raw_qty)
            if received is None and not value(raw_date):
                continue
            if received == 0 and not value(raw_date):
                continue
            receipt = {k:rec[k] for k in ("project_name","project_key","order_id","po_id","request_id",
                       "material_id","unit","unit_conflicts_with_master")}
            receipt_date = parsed_date(rec,f"receipt_date_{slot}",raw_date)
            if received is not None and received != 0 and not value(raw_date):
                flag(rec,f"receipt_date_{slot}","receipt_with_quantity_missing_date")
            if received is None:
                flag(rec,f"receipt_quantity_{slot}","receipt_date_without_quantity")
            receipt.update(ref, receipt_slot=slot, receipt_id=f"{ref['source_line_id']}:{slot}",
                           received_date=receipt_date, received_date_raw=text(raw_date), received_quantity=received)
            receipts.append(receipt)
            if received is not None:
                subtotal += received
                count += 1
        rec["receipt_rows_with_quantity"] = count
        rec["receipt_total_from_slots"] = subtotal if count else None
        reported = rec["received_reported"]
        rec["receipt_difference"] = reported - subtotal if reported is not None and count else None
        if reported is not None and reported > 0 and not count:
            flag(rec,"received_reported","reported_receipts_without_detail",reported)
        if rec["receipt_difference"] is not None and abs(rec["receipt_difference"]) > Decimal("0.000001"):
            flag(rec,"received_reported","receipt_total_mismatch",rec["receipt_difference"])
        orders.append(rec)
    tables["theo_doi_mua"] = orders
    tables["nhan_hang"] = receipts

    output_summary = {}
    for name, rows in tables.items():
        if not rows:
            continue
        keys = list(rows[0])
        with (out / f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        output_summary[name] = len(rows)
    with (out/"dong_can_kiem_tra.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=["source_file","source_sheet","source_row",
            "source_line_id","field","reason","raw_value"])
        writer.writeheader()
        writer.writerows(quality)
    return {
        "table_rows":output_summary, "audit_rows":len(quality),
        "audit_by_reason":dict(Counter(row["reason"] for row in quality)),
        "discarded_nondata_rows":dict(skips),
        "source_exact_overlaps":{tab:(exact_rows[tab,"bom_chiet_tinh.xlsm"] &
                                     exact_rows[tab,"bom_chiet_tinh_2.xlsm"]).total() for tab in ("CHIẾT TÍNH","BOM")},
        "catalog_unique_codes":len({r["material_id"] for r in materials if r["material_id"]}),
        "psx_group_matches": {
            name: {"distinct_complete_keys": len(keys), "matched_in_psx": len(keys.keys() & scope_counts["psx"].keys())}
            for name, keys in scope_counts.items() if name != "psx"
        },
        "factory_made_by_stage":{"estimate":sum(r["factory_made"] for r in estimate),
                                 "bom":sum(r["factory_made"] for r in bom)},
        "units_filled_from_master":{name:sum(r.get("unit_source")=="master" for r in rows)
                                    for name,rows in (("estimate",estimate),("bom",bom),("purchase",orders))},
        "received_lines_with_quantity_missing_usable_date":sum(
            r["received_quantity"] not in (None,0) and not r["received_date"] for r in receipts),
    }


def main():
    parser = argparse.ArgumentParser(description="Làm sạch bộ dữ liệu PSX, BOM và mua hàng từ thư mục Drive đồng bộ hoặc bản ZIP.")
    parser.add_argument("--input", type=Path, required=True, help="Thư mục chứa 5 Excel hoặc file ZIP đã tải")
    parser.add_argument("--output", type=Path, required=True, help="Thư mục mới để xuất CSV")
    args = parser.parse_args()
    if args.output.exists() and any(p.name != ".input-cache" for p in args.output.iterdir()):
        parser.error("Chọn thư mục đầu ra mới.")
    data, manifest = load_inputs(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    result = clean(data,args.output)
    result["processed_at"] = datetime.now().astimezone().isoformat()
    result["sources"] = manifest
    (args.output/"tom_tat_kiem_tra.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="sources"},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
