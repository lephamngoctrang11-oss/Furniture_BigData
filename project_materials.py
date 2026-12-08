from __future__ import annotations

from collections import defaultdict
import re
import unicodedata

import pandas as pd

FILES = (
    "psx_hang_muc.csv", "tien_do_san_xuat.csv", "tien_do_lien_ket_psx.csv",
    "bom_phat_hanh.csv", "chiet_tinh_thanh_vien.csv", "nhan_hang.csv",
)
SCOPE = ["project_key", "order_id", "psx_group_id"]
MATERIAL = ["project_key", "material_id", "unit"]
ORDER_MATERIAL = ["project_key", "order_id", "material_id", "unit"]
ACTIVE = {"chưa có bom", "chưa đồng bộ", "chưa giao hàng", "đã có bom"}
STATUS_LABELS = {"chưa có bom": "Chưa có BOM", "chưa giao hàng": "Chưa giao hàng",
                 "chưa đồng bộ": "Đang giao hàng / Chưa đồng bộ", "đã có bom": "Đã có BOM"}
CLOSED = {"đã đồng bộ", "hủy"}
SPECIAL = {"cancelled", "outsourced", "pillow_only", "review"}
STOCK_REVIEW_REASONS = ("Tồn âm", "Tồn bằng 0", "Lệch đơn vị ở kho này", "Chưa thấy mã ở kho này")


def _scope_records(frame):
    return frame.loc[frame[SCOPE].ne("").all(axis=1)]


def _empty_aggregate():
    return pd.DataFrame(columns=MATERIAL + ["bom_quantity", "estimated_quantity", "priority"])


def project_materials(folder, parquet=False):
    if parquet:
        frames = [pd.read_parquet((folder / filename).with_suffix(".parquet")).astype("string").fillna("")
                  for filename in FILES]
    else:
        frames = [pd.read_csv(folder / filename, dtype=str, keep_default_na=False) for filename in FILES]
    *planning, receipts = frames
    demand_lines, audit, project_names = resolve_project_demand(*planning)
    demand = _aggregate_demand(demand_lines, MATERIAL) if not demand_lines.empty else _empty_aggregate()
    receipts["received_quantity"] = pd.to_numeric(receipts["received_quantity"], errors="coerce").astype("float64")
    receipts = receipts.loc[
        receipts[MATERIAL].ne("").all(axis=1) & receipts["unit_conflicts_with_master"].ne("True")
        & receipts["received_quantity"].notna()
    ].copy()
    for row in receipts[["project_key", "project_name"]].drop_duplicates().itertuples(index=False):
        project_names.setdefault(row.project_key, row.project_name)
    receipts["missing_receipt_date"] = receipts["received_date"].eq("")
    received = receipts.groupby(MATERIAL, as_index=False).agg(
        received_quantity=("received_quantity", "sum"), receipts_without_date=("missing_receipt_date", "sum"),
    )
    result = demand.merge(received, on=MATERIAL, how="outer", validate="one_to_one")
    result.insert(0, "project_name", result["project_key"].map(project_names).fillna(result["project_key"]))
    result["tracked_demand"] = result["bom_quantity"] + result["estimated_quantity"]
    result["receipt_difference"] = (result["received_quantity"] - result["tracked_demand"]).round(6)
    return result.sort_values(["priority", "project_key", "material_id", "unit"]), audit


def _aggregate_demand(lines, keys):
    return lines.groupby(keys, as_index=False).agg(
        bom_quantity=("bom_quantity", "sum"), estimated_quantity=("estimated_quantity", "sum"),
        priority=("priority", "min"), material_name=("material_name", "first"),
    )


def resolve_project_demand(*frames):
    master, progress, links, bom, estimates = [frame.astype("string").fillna("") for frame in frames]
    aliases = defaultdict(set)
    special = defaultdict(set)
    project_names = {}
    for row in _scope_records(master).itertuples():
        scope = (row.project_key, row.order_id, row.psx_group_id)
        aliases[scope].add(scope)
        if row.psx_member_id:
            aliases[(row.project_key, row.order_id, row.psx_member_id)].add(scope)
        if row.status in SPECIAL:
            special[scope].add(row.status)
        project_names.setdefault(row.project_key, row.project_name)

    statuses = defaultdict(set)
    priorities = {}
    progress["priority"] = pd.to_numeric(progress["priority"], errors="coerce").astype("float64")
    joined = links.merge(progress[["source_line_id", "delivery_status", "priority"]],
                         on="source_line_id", validate="many_to_one")
    ambiguous = set()
    for row in joined.itertuples():
        code = (row.project_key, row.order_id, row.psx_code)
        candidates = aliases.get(code, {code})
        if len(candidates) != 1:
            ambiguous.update(candidates)
            continue
        scope, = candidates
        status = row.delivery_status.strip().casefold()
        statuses[scope].add("chưa đồng bộ" if status == "đang giao hàng" else status)
        if pd.notna(row.priority):
            priorities[scope] = min(priorities.get(scope, row.priority), row.priority)

    sources = {
        "BOM phát hành": _scope_records(bom).groupby(SCOPE, sort=False),
        "Chiết tính": _scope_records(estimates).groupby(SCOPE, sort=False),
    }
    scope_keys = set(statuses).union(ambiguous, *(source.indices for source in sources.values()))
    demand_parts = []
    audit_rows = []
    for scope in sorted(scope_keys):
        status = statuses.get(scope, set())
        source_name = next((name for name, source in sources.items() if scope in source.indices), "")
        if status == {"chưa có bom"} and scope in sources["Chiết tính"].indices:
            source_name = "Chiết tính"
        priority = priorities.get(scope)
        summary = dict(zip(SCOPE, scope, strict=True))
        project_key = scope[0]
        if scope in ambiguous:
            result = "Mã tiến độ ghép với nhiều nhóm"
        elif status and status <= CLOSED:
            result = "Đã đóng"
        elif not status or not status <= ACTIVE:
            result = "Cần xác nhận trạng thái tiến độ"
        elif special[scope]:
            result = "Có phiếu Hủy, OS, Gối hoặc trạng thái cần xác nhận"
        elif not source_name:
            result = "Thiếu BOM và chiết tính"
        else:
            data = sources[source_name].get_group(scope)
            project_names.setdefault(project_key, data["project_name"].iloc[0])
            quantities = pd.to_numeric(data["total_quantity"], errors="coerce").astype("float64")
            external = data.loc[data["factory_made"].ne("True")].copy()
            external["quantity"] = quantities.loc[external.index]
            is_eligible = (external["eligible_for_review_totals"].eq("True")
                           & external["quantity"].notna() & external["quantity"].ge(0))
            if data["source_file"].nunique() > 1 or data["version"].nunique() > 1:
                result = "Nhiều file hoặc phiên bản, cần chọn bản hiệu lực"
            elif source_name == "BOM phát hành" and "chưa có bom" in status:
                result = "Có dòng BOM nhưng tiến độ ghi chưa có BOM"
            elif not is_eligible.all():
                result = "Có dòng thiếu khóa, đơn vị hoặc lượng cần kiểm tra"
            elif external.empty:
                result = "Chỉ có hạng mục nhà máy tự làm"
            else:
                column = "bom_quantity" if source_name == "BOM phát hành" else "estimated_quantity"
                demand = external[[*ORDER_MATERIAL, "psx_group_id"]].assign(
                    bom_quantity=0.0, estimated_quantity=0.0, priority=priority,
                    material_name=external.get("material_name", ""),
                )
                demand[column] = external["quantity"]
                demand_parts.append(demand)
                result = "Tính theo BOM" if source_name == "BOM phát hành" else "Tạm tính theo chiết tính"
        audit_rows.append(summary | {"progress_status": " / ".join(sorted(status)), "priority": priority,
                                     "demand_source": source_name, "result": result})

    lines = pd.concat(demand_parts, ignore_index=True) if demand_parts else pd.DataFrame(columns=[
        *ORDER_MATERIAL, "psx_group_id", "bom_quantity", "estimated_quantity", "priority", "material_name",
    ])
    audit = pd.DataFrame.from_records(
        audit_rows, columns=SCOPE + ["progress_status", "priority", "demand_source", "result"]
    )
    return lines, audit, project_names


def review_project_stock(materials, inventory, warehouse):
    keys = ["material_id", "unit"]
    stock = inventory.loc[inventory["warehouse_id"].eq(warehouse)]
    result = materials.merge(stock[[*keys, "stock_quantity", "stock_date"]], how="left", on=keys,
                             validate="one_to_one")
    result["warehouse_id"] = warehouse
    quantity = result["stock_quantity"]
    demand = result["tracked_demand"].fillna(0).gt(0)
    known_code = result["material_id"].isin(stock["material_id"])
    result["stock_review"] = "Chưa có nhu cầu dương"
    result.loc[demand & quantity.gt(0), "stock_review"] = "Tồn dương theo báo cáo"
    result.loc[demand & quantity.lt(0), "stock_review"] = STOCK_REVIEW_REASONS[0]
    result.loc[demand & quantity.eq(0), "stock_review"] = STOCK_REVIEW_REASONS[1]
    result.loc[demand & quantity.isna() & known_code, "stock_review"] = STOCK_REVIEW_REASONS[2]
    result.loc[demand & quantity.isna() & ~known_code, "stock_review"] = STOCK_REVIEW_REASONS[3]

    other = inventory.loc[inventory["warehouse_id"].ne(warehouse) & inventory["stock_quantity"].gt(0)]
    warehouses = other.groupby(keys, as_index=False)["warehouse_id"].agg(lambda ids: ", ".join(sorted(set(ids))))
    result = result.merge(warehouses.rename(columns={"warehouse_id": "other_warehouses"}), how="left", on=keys,
                          validate="one_to_one")
    result.loc[~result["stock_review"].isin(STOCK_REVIEW_REASONS), "other_warehouses"] = None
    return result.sort_values(["priority", *keys])


def _stock_note_quantity(note, unit):
    note = unicodedata.normalize("NFC", note).casefold().strip()
    unit = re.escape(unicodedata.normalize("NFC", unit).strip().casefold())
    match = re.match(rf"^sdtk\s+([0-9]+(?:[.,][0-9]+)?)\s+{unit}(?=\s*[,;(]|\s*$)", note) if unit else None
    return float(match[1].replace(",", ".")) if match else None


def purchase_lines(purchase, quality):
    stock_notes = quality.loc[quality["field"].eq("stock_used_quantity") & quality["reason"].eq("invalid_quantity"),
                             ["source_line_id", "raw_value"]].rename(columns={"raw_value": "stock_note"})
    lines = purchase.merge(stock_notes.drop_duplicates("source_line_id"), on="source_line_id", how="left",
                           validate="one_to_one")
    numeric = ["requested_quantity", "to_buy_quantity", "stock_used_quantity", "received_reported",
               "receipt_total_from_slots", "pending_reported"]
    lines[numeric] = lines[numeric].apply(pd.to_numeric, errors="coerce")
    lines["stock_note"] = lines["stock_note"].fillna("")
    for index, row in lines.loc[lines["stock_note"].ne("") & lines["stock_used_quantity"].isna(),
                                ["stock_note", "unit"]].fillna("").iterrows():
        lines.at[index, "stock_used_quantity"] = _stock_note_quantity(row.stock_note, row.unit)
    codes = lines["po_id"].fillna("").str.upper().str.replace(r"\s+", "", regex=True)
    cancelled = lines["purchase_progress"].fillna("").str.strip().str.lower().isin({"hủy", "huỷ", "hủy bỏ", "huỷ bỏ"})
    linked = lines[ORDER_MATERIAL].fillna("").ne("").all(axis=1)
    conflicting = lines["unit_conflicts_with_master"].astype("string").str.lower().eq("true").fillna(False)
    active = linked & ~cancelled & ~conflicting
    business_columns = [column for column in lines.columns if not column.startswith("source_")]
    repeated = lines.loc[active, business_columns].duplicated()
    duplicates = lines.index.isin(repeated.index[repeated])
    lines["purchase_status"] = "Tính vào đối chiếu"
    lines.loc[~linked, "purchase_status"] = "Thiếu khóa đối chiếu"
    lines.loc[conflicting, "purchase_status"] = "Lệch đơn vị danh mục"
    lines.loc[cancelled, "purchase_status"] = "Đã hủy"
    lines.loc[duplicates, "purchase_status"] = "Trùng nội dung"
    confirmed = codes.str.match(r"^PO[\d/_.-]")
    lines["ordered_quantity"] = lines["to_buy_quantity"].where(confirmed)
    lines["received_quantity"] = lines["received_reported"].combine_first(lines["receipt_total_from_slots"])
    pending = lines["pending_reported"].combine_first(lines["ordered_quantity"] - lines["received_quantity"])
    lines["incoming_quantity"] = pending.clip(lower=0).where(confirmed)
    lines["has_po"] = confirmed
    return lines


def project_purchase_plan(demand, purchase, scopes):
    selected = demand.merge(scopes[SCOPE].drop_duplicates(), on=SCOPE, how="inner", validate="many_to_one")
    result = _aggregate_demand(selected, ORDER_MATERIAL)
    result["tracked_demand"] = result["bom_quantity"] + result["estimated_quantity"]
    full = _aggregate_demand(demand, ORDER_MATERIAL)
    full["order_open_demand"] = full["bom_quantity"] + full["estimated_quantity"]
    result = result.merge(full[[*ORDER_MATERIAL, "order_open_demand"]], on=ORDER_MATERIAL, validate="one_to_one")

    counted = purchase.loc[purchase["purchase_status"].eq("Tính vào đối chiếu")].copy()
    counted["unquantified_stock"] = counted["stock_note"].ne("") & counted["stock_used_quantity"].isna()
    amounts = ["requested_quantity", "to_buy_quantity", "ordered_quantity", "received_quantity",
               "incoming_quantity", "stock_used_quantity"]
    supply = counted.groupby(ORDER_MATERIAL, as_index=False)[amounts].sum(min_count=1)
    checks = counted.groupby(ORDER_MATERIAL, as_index=False).agg(
        purchase_rows=("purchase_status", "size"), po_rows=("has_po", "sum"),
        unquantified_stock=("unquantified_stock", "sum"), receipt_rows=("received_quantity", "count"),
        incoming_rows=("incoming_quantity", "count"),
    )
    result = result.merge(supply.merge(checks, on=ORDER_MATERIAL, validate="one_to_one"),
                          how="left", on=ORDER_MATERIAL, validate="one_to_one")
    receipt_known = result["purchase_rows"].eq(result["receipt_rows"]) & result["purchase_rows"].notna()
    incoming_known = result["po_rows"].eq(result["incoming_rows"]) & result["po_rows"].notna()
    result["receipt_gap"] = (result["order_open_demand"] - result["received_quantity"]
                             - result["stock_used_quantity"].fillna(0)).clip(lower=0).round(6).where(receipt_known)
    result["gap_after_incoming"] = (result["receipt_gap"] - result["incoming_quantity"].fillna(0)) \
        .clip(lower=0).round(6).where(incoming_known)
    result["follow_up"] = "Đối chiếu phiếu xuất và phân bổ tồn"
    result.loc[result["gap_after_incoming"].gt(0), "follow_up"] = "Rà soát lượng chưa có PO bù"
    result.loc[result["receipt_gap"].gt(0) & result["gap_after_incoming"].eq(0), "follow_up"] = "Theo dõi hàng về"
    result.loc[~receipt_known | ~incoming_known, "follow_up"] = "Kiểm tra chứng từ mua và nhận"
    result.loc[result["purchase_rows"].isna(), "follow_up"] = "Chưa khớp hồ sơ mua"
    return result.sort_values(["priority", "order_id", "material_id", "unit"])
