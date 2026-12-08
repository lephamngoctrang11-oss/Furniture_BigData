from __future__ import annotations

import json
from datetime import date

import pandas as pd
import streamlit as st

from drive_dataset import COUNT_FIELDS, INVENTORY, ISSUES, QUANTITY_FIELDS, bundle_metadata, csv_id, inventory_id
from issue_dashboard import display_quantity, issue_view, prepare_issues
from planning import purchase_scenario
from project_dashboard import render_project_plan

LABELS = {
    "project_name": "Công trình", "project_key": "Khóa công trình", "order_id": "Số ĐH",
    "source_file": "File nguồn", "source_sheet": "Sheet", "source_row": "Dòng Excel",
    "material_id": "Mã vật tư", "material_name": "Tên vật tư", "unit": "Đơn vị",
    "psx_group_id": "Nhóm PSX", "psx_member_id": "Mã NM", "psx_code_raw": "Mã NM nguồn",
    "psx_name": "Tên PSX", "item_name": "Tên hạng mục", "item_id": "Mã hạng mục",
    "item_description": "Chi tiết hạng mục", "psx_date": "Ngày PSX", "psx_date_raw": "Ngày PSX nguồn",
    "psx_quantity": "KL PSX", "boq_quantity": "KL BOQ", "psx_id": "Mã PSX", "boq_unit": "ĐVT BOQ",
    "delivery_status": "Tiến độ", "priority": "Ưu tiên", "delivery_plan_raw": "Mốc bàn giao nguồn",
    "factory_made": "Nhà máy tự làm", "version": "Phiên bản", "product_name": "Tên sản phẩm",
    "total_quantity": "Tổng định mức", "rate": "Định mức", "entry_date": "Ngày nhập",
    "eligible_for_review_totals": "Đủ trường để đối chiếu",
    "request_id": "Số YCVT", "po_id": "Số PO", "requested_quantity": "SL yêu cầu",
    "stock_used_quantity": "Lấy từ tồn", "to_buy_quantity": "SL cần mua",
    "received_reported": "Đã về theo báo cáo", "pending_reported": "Chưa về",
    "receipt_total_from_slots": "Tổng các lần nhận", "received_date": "Ngày nhận",
    "received_date_raw": "Ngày nhận nguồn", "received_quantity": "SL nhận",
    "supplier": "Nhà cung cấp", "psx_code": "Mã liên kết", "source_line_id": "ID dòng nguồn",
    "warehouse_id": "Mã kho", "stock_quantity": "Tồn theo báo cáo", "stock_date": "Ngày chốt tồn",
    "week": "Tuần bắt đầu", "prediction": "SL dự báo", "model": "Phương pháp", "partial_week": "Tuần dở dang",
}


def render_overview():
    topic, team = st.columns([3, 2])
    with topic.container(border=True):
        st.subheader("Thông tin đề tài")
        st.markdown("**Xây dựng hệ thống Big Data ứng dụng Apache Spark và Machine Learning "
                    "trong dự báo nhu cầu vật tư ngành nội thất**")
        st.write("Theo dõi nhu cầu vật tư theo BOM hoặc chiết tính, đối chiếu lượng đã về và "
                 "xác định nhóm PSX cần rà soát theo công trình.")
        st.caption("Học phần Big Data · PySpark, Spark SQL và Streamlit")
    with team.container(border=True):
        st.subheader("Nhóm thực hiện")
        st.markdown("Lớp **`LT_K2026.1.CNTT`**")
        st.markdown("**Lê Phạm Ngọc Trang** · MSSV `26410136`")
        st.markdown("**Nguyễn Thị Thùy Trang** · MSSV `26410137`")


@st.cache_data(show_spinner=False)
def read_bundle_table(path, version):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    numbers = (COUNT_FIELDS | QUANTITY_FIELDS) & set(frame.columns)
    for name in numbers:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def show_table(frame, columns):
    st.dataframe(frame[columns], hide_index=True, column_config=LABELS)


def project_rows(frame, widget_key):
    projects = frame.loc[frame["project_key"].fillna("").ne(""), ["project_key", "project_name"]]
    names = projects.drop_duplicates("project_key").set_index("project_key")["project_name"]
    selected = st.selectbox("Công trình", sorted(names.index), index=None, placeholder="Tất cả công trình",
                            key=widget_key, format_func=lambda key: names.get(key, key) or key)
    return frame if selected is None else frame.loc[frame["project_key"].eq(selected)]


def catalog_view(catalog, bom):
    catalog = catalog.loc[catalog["material_id"].fillna("").ne("")].drop_duplicates(
        ["material_id", "material_name", "unit"]
    ).copy()
    catalog["has_bom"] = catalog["material_id"].isin(bom["material_id"])
    st.subheader(f"Danh mục có {catalog['material_id'].nunique():,} mã")
    labels = {"material_id": "Mã vật tư", "material_name": "Tên vật tư", "unit": "Đơn vị"}
    field_col, search_col, clear_col = st.columns([2, 5, 2], vertical_alignment="bottom")

    def clear():
        st.session_state["drive_catalog_query"] = None

    def reset():
        clear()
        st.session_state["drive_catalog_field"] = "all"

    field = field_col.selectbox("Lọc theo cột", ["all", *labels, "has_bom"], key="drive_catalog_field",
                               format_func=lambda key: labels.get(key, {"has_bom": "Có BOM"}.get(key, "Tất cả cột")),
                               on_change=clear)
    names = catalog["material_id"] + " · " + catalog["material_name"].fillna("")
    if field == "has_bom":
        options = ["Có", "Không"]
    else:
        series = names if field == "all" else catalog[field]
        options = sorted(set(series.dropna()) - {""}, key=str.casefold)
    query = search_col.selectbox("Tìm vật tư", options, index=None, placeholder="Gõ hoặc chọn giá trị",
                                 accept_new_options=field != "has_bom", key="drive_catalog_query")
    clear_col.button("Xóa bộ lọc", on_click=reset)
    if query and query.strip():
        if field == "has_bom":
            catalog = catalog.loc[catalog[field].eq(query == "Có")]
        elif query in options:
            catalog = catalog.loc[(names if field == "all" else catalog[field]).eq(query)]
        else:
            fields = list(labels) if field == "all" else [field]
            mask = catalog[fields].apply(lambda values: values.str.contains(query.strip(), case=False,
                                                                            regex=False, na=False))
            catalog = catalog.loc[mask.any(axis=1)]
        st.caption(f"Tìm thấy {len(catalog):,} dòng.")
    st.dataframe(catalog[["material_id", "material_name", "unit", "has_bom"]], hide_index=True,
                 column_config=labels | {"has_bom": "Có BOM"})


def inventory_view(frame):
    stock_date = pd.to_datetime(frame["stock_date"], errors="coerce").max()
    st.caption(f"Ngày chốt tồn: {stock_date:%d/%m/%Y}" if pd.notna(stock_date) else "Ngày chốt tồn: chưa xác nhận")
    st.info("Số lượng phản ánh tồn trên báo cáo theo từng kho. Để tính lượng có thể cấp cho một công trình, "
            "cần biết phần tồn đã dành cho công trình và lượng đã xuất.")
    warehouse, search, balance, clear = st.columns([2, 4, 2, 2], vertical_alignment="bottom")

    def reset():
        st.session_state["inventory_warehouse"] = None
        st.session_state["inventory_query"] = None
        st.session_state["inventory_balance"] = "Tất cả"

    selected = warehouse.selectbox("Kho", sorted(frame["warehouse_id"].unique()), index=None,
                                    placeholder="Tất cả kho", key="inventory_warehouse")
    names = frame["material_id"] + " · " + frame["material_name"]
    basis = frame if selected is None else frame.loc[frame["warehouse_id"].eq(selected)]
    options = sorted(names.loc[basis.index].unique(), key=str.casefold)
    query = search.selectbox("Tìm theo mã hoặc tên vật tư", options, index=None, accept_new_options=True,
                             placeholder="Gõ hoặc chọn vật tư", key="inventory_query")
    state = balance.selectbox("Số lượng tồn", ["Tất cả", "Dương", "Bằng 0", "Âm"], key="inventory_balance")
    clear.button("Xóa bộ lọc", on_click=reset)
    if query and query.strip():
        matches = names.eq(query) if query in options else names.str.contains(query.strip(), case=False, regex=False)
        basis = basis.loc[matches.loc[basis.index]]
    if state != "Tất cả":
        quantity = basis["stock_quantity"]
        basis = basis.loc[{"Dương": quantity.gt(0), "Bằng 0": quantity.eq(0), "Âm": quantity.lt(0)}[state]]
    metrics = st.columns(3)
    metrics[0].metric("Mã vật tư", f"{basis['material_id'].nunique():,}")
    metrics[1].metric("Kho", f"{basis['warehouse_id'].nunique():,}")
    metrics[2].metric("Dòng tồn âm", f"{basis['stock_quantity'].lt(0).sum():,}")
    if basis.empty:
        st.info("Không tìm thấy dòng nào theo bộ lọc đang chọn.")
        return
    columns = ["material_id", "material_name", "unit", "warehouse_id", "stock_quantity", "source_row"]
    basis = basis.sort_values(["material_id", "unit", "warehouse_id"])
    show_table(basis, columns)
    st.download_button("Tải CSV tồn kho", basis.to_csv(index=False).encode("utf-8-sig"),
                       file_name="ton_kho_da_loc.csv", mime="text/csv")


def forecast_view(path, metadata, snapshot_matches, issue_data=None):
    if not snapshot_matches or not metadata.get("forecast_ready"):
        st.info("Chạy `python run.py --clean-data ..\\Du_lieu_sach` để huấn luyện lại theo bảng kê hiện hành."
                if issue_data is not None else "Cần nhập bảng kê phiếu xuất thực tế để huấn luyện và đánh giá.")
        return
    def read_output(name):
        file = path / name
        return read_bundle_table(file, file.stat().st_mtime_ns)

    history = read_output("weekly_demand.parquet")
    forecasts = read_output("forecast_by_method.parquet")
    selected = read_output("forecast.parquet")
    methods = {"Mean4": "Trung bình 4 tuần", "RandomForest": "Random Forest", "XGBoost": "XGBoost", "Selected": "Tự động"}
    bounds = pd.Timestamp(metadata["observed_through"])
    types = ", ".join(metadata.get("issue_types") or [])
    st.caption(f"Phiếu xuất thực tế{' · Loại ' + types if types else ''} · Chốt lịch sử {bounds:%d/%m/%Y} · "
               "Dự báo lượng xuất gộp các kho theo mã và đơn vị.")
    active_weeks = history.assign(active=history["quantity"].gt(0)).groupby(["material_id", "unit"])["active"].sum()
    keys = list(forecasts[["material_id", "unit"]].drop_duplicates().itertuples(index=False, name=None))
    keys.sort(key=lambda item: (-int(active_weeks.get(item, 0)), *item))
    if not keys:
        st.info("Chưa có mã vật tư đủ lịch sử xuất để hiển thị dự báo.")
        return
    names = {}
    if issue_data is not None:
        names = issue_data.dropna(subset=["material_name"]).drop_duplicates(["material_id", "unit"]).set_index(
            ["material_id", "unit"])["material_name"].to_dict()
    from_dispatch = st.session_state.get("material_from_dispatch")
    if from_dispatch is not None and from_dispatch not in keys:
        st.info(f"Mã {from_dispatch[0]} · {from_dispatch[1]} chưa đủ lịch sử để dự báo. Chọn mã khác để phân tích.")
    filters, model_col = st.columns([3, 2])
    key = filters.selectbox("Mã vật tư và đơn vị", keys,
                            index=keys.index(from_dispatch) if from_dispatch in keys else 0,
                            format_func=lambda item: f"{item[0]} · {item[1]}" + (f" · {names[item]}" if names.get(item) else ""))
    method = model_col.selectbox("Phương pháp", [None, *metadata["candidate_methods"]],
                                 format_func=lambda name: methods.get(name, "Tự động"))
    forecast = forecasts.loc[forecasts["model"].eq(method)] if method else selected
    past = history.loc[history["material_id"].eq(key[0]) & history["unit"].eq(key[1])]
    future = forecast.loc[forecast["material_id"].eq(key[0]) & forecast["unit"].eq(key[1])].copy()
    future["week"] = pd.to_datetime(future["week"])
    full = future.loc[~future["partial_week"]]
    if not full.empty and (full["week"].max() + pd.Timedelta(days=6)).date() < date.today():
        st.warning("Kỳ dự báo này đã qua. Cần bảng kê mới hơn để lập kế hoạch cho các tuần sắp tới.")
    metrics = st.columns(3)
    metrics[0].metric("Tuần có phát sinh xuất", f"{int(active_weeks.get(key, 0))}/{len(past)}")
    metrics[1].metric(f"Tổng dự báo {len(full)} tuần đầy đủ", f"{display_quantity(full['prediction'].sum())} {key[1]}")
    metrics[2].metric("Phương pháp đang xem", methods[future["model"].iloc[0]])
    if method is None:
        st.caption("Tự động chọn theo MAE trên giai đoạn chọn mô hình của đơn vị đo. Tuần dở dang được ghi riêng trong bảng.")
    observed = past.assign(week=pd.to_datetime(past["week"])).set_index("week")["quantity"].rename("Xuất thực tế")
    prediction = future.assign(week=pd.to_datetime(future["week"])).set_index("week")["prediction"].rename("Dự báo")
    st.line_chart(pd.concat([observed, prediction], axis=1).sort_index(),
                  x_label="Tuần bắt đầu", y_label=key[1])
    display = future.assign(model=future["model"].replace(methods))
    show_table(display, ["week", "prediction", "model", "partial_week"])
    st.download_button("Tải dự báo mã đang xem", display.to_csv(index=False).encode("utf-8-sig"),
                       file_name="du_bao_tuan.csv", mime="text/csv")

    with st.expander("Ước tính nhu cầu trong thời gian chờ hàng"):
        st.caption(f"Tính từ sau ngày chốt {bounds:%d/%m/%Y}, chia đều dự báo tuần theo ngày. "
                   "Nhập tồn khả dụng và lượng hàng chắc chắn về của cùng phạm vi dự báo.")
        time_col, stock_col, incoming_col = st.columns(3)
        lead = time_col.number_input("Số ngày chờ", min_value=1, max_value=180, value=14)
        on_hand = stock_col.number_input(f"Tồn khả dụng ({key[1]})", min_value=0.0, value=None, format="%.2f")
        inbound = incoming_col.number_input(f"Hàng về trong kỳ ({key[1]})", min_value=0.0, value=None, format="%.2f")
        if on_hand is not None and inbound is not None:
            scenario = purchase_scenario(future, bounds.date(), lead, on_hand, inbound)
            if scenario["net_shortfall"] is None:
                st.info(f"Dự báo chỉ bao phủ {scenario['covered_days']}/{lead} ngày.")
            else:
                st.metric("Lượng thiếu theo kịch bản", f"{display_quantity(scenario['net_shortfall'])} {key[1]}")

    st.subheader("Kiểm tra dự báo trên lịch sử")
    holdout = read_output("holdout_predictions.parquet")
    checked = holdout.loc[holdout["material_id"].eq(key[0]) & holdout["unit"].eq(key[1])
                          & holdout["model"].eq(method or "Selected")].dropna(subset=["prediction"])
    if not checked.empty:
        comparison = checked.assign(week=pd.to_datetime(checked["week"])).set_index("week")[["quantity", "prediction"]]
        st.line_chart(comparison.rename(columns={"quantity": "Xuất thực tế", "prediction": "Dự báo kiểm tra"}),
                      x_label="Tuần bắt đầu", y_label=key[1])
    else:
        st.info("Chuỗi này chưa có dự báo hợp lệ trong giai đoạn kiểm tra.")
    metrics = read_output("series_metrics.csv")
    for column in ("MAE", "RMSE", "MAPE", "observations", "mape_observations"):
        metrics[column] = pd.to_numeric(metrics[column], errors="coerce")
    model_scores = metrics.loc[metrics["material_id"].eq(key[0]) & metrics["unit"].eq(key[1])]
    st.dataframe(model_scores.assign(model=model_scores["model"].replace(methods))[
        ["model", "MAE", "RMSE", "MAPE", "observations", "mape_observations"]], hide_index=True,
        column_config=LABELS | {"observations": "Tuần kiểm tra", "mape_observations": "Tuần tính MAPE"})
    st.caption("Sai số trên các tuần kiểm tra giữ lại. MAPE chỉ tính tuần có lượng thực tế dương.")


def render(folder, output, render_project_materials):
    manifest, bundle_id = bundle_metadata(folder)
    build_dir = output if (output / "danh_muc_vat_tu.parquet").is_file() else output / "drive"
    metadata_path = build_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    current = metadata.get("dataset") == "drive_clean" and metadata.get("bundle_id") == bundle_id
    stock_id = inventory_id(folder)
    issues_id = csv_id(folder, ISSUES)

    def table(name):
        parquet = build_dir / f"{name}.parquet"
        path = parquet if current and parquet.is_file() else folder / f"{name}.csv"
        return read_bundle_table(path, path.stat().st_mtime_ns)

    def optional_table(name, digest, metadata_field):
        if digest is None:
            return None
        parquet = build_dir / f"{name}.parquet"
        path = parquet if current and metadata.get(metadata_field) == digest and parquet.is_file() else (
            folder / f"{name}.csv"
        )
        return read_bundle_table(path, path.stat().st_mtime_ns)

    def inventory_table():
        return optional_table(INVENTORY, stock_id, "inventory_id")

    def issues_table():
        return optional_table(ISSUES, issues_id, "issues_id")

    def overview_page():
        rows = manifest["table_rows"]
        metrics = st.columns(4)
        for widget, (label, count) in zip(metrics, (
            ("Mã vật tư", manifest["catalog_unique_codes"]), ("Hạng mục PSX", rows["psx_hang_muc"]),
            ("Dòng BOM", rows["bom_phat_hanh"]), ("Lần nhận hàng", rows["nhan_hang"]),
        ), strict=True):
            with widget.container(border=True):
                st.metric(label, f"{count:,}")
        issue_data = issues_table()
        if issue_data is not None and not issue_data.empty:
            actual = prepare_issues(issue_data)
            start, end = actual["issue_date"].min(), actual["issue_date"].max()
            if pd.notna(start):
                st.caption(f"Lịch sử xuất kho {start:%d/%m/%Y}–{end:%d/%m/%Y} · {len(actual):,} dòng chứng từ ERP.")
        st.subheader("Công việc vật tư")
        for panel, target, heading, description in zip(st.columns(3), (dispatch_nav, project_nav, forecast_nav), (
            "Tra phiếu xuất", "Đối chiếu công trình", "Dự báo lượng xuất",
        ), (
            "Tìm mã, kho, công trình và lượng đã xuất.",
            "Kiểm tra nhu cầu, đơn mua, hàng về và phiếu xuất.",
            "Xem nhu cầu theo tuần, thử kịch bản chờ hàng.",
        ), strict=True):
            with panel.container(border=True):
                st.page_link(target, label=heading, icon=target.icon)
                st.caption(description)
        with st.container(border=True):
            st.subheader("Tình trạng theo dõi sản xuất")
            statuses = table("tien_do_san_xuat")["delivery_status"].fillna("").replace("", "Chưa xác định")
            counts = statuses.value_counts().rename_axis("Tình trạng").reset_index(name="Số dòng")
            st.bar_chart(counts, x="Tình trạng", y="Số dòng", horizontal=True, height=280)
            st.caption("Đếm theo dòng tiến độ sản xuất. Một nhóm PSX có thể xuất hiện ở nhiều dòng.")
        render_overview()

    def project_page():
        mode = st.radio("Nội dung", ["Kế hoạch và mua hàng", "Rà soát tồn kho"], horizontal=True)
        inventory = inventory_table()
        if mode == "Kế hoạch và mua hàng":
            render_project_plan(table, inventory, issues_table())
        else:
            render_project_materials(build_dir if current else folder, parquet=current, inventory=inventory)

    def catalog_page():
        catalog_view(table("danh_muc_vat_tu"), table("bom_phat_hanh"))

    def inventory_page():
        frame = inventory_table()
        if frame is None:
            st.info("Chưa có báo cáo tồn kho. Dùng `import_inventory.py` để nhập báo cáo Excel `.xls`.")
        else:
            inventory_view(frame)

    def dispatch_page():
        issue_view(issues_table(), forecast_nav)

    def production_page():
        mode = st.selectbox("Bảng sản xuất", ["Tiến độ", "Hạng mục PSX", "Tracking PSX", "Liên kết tiến độ và PSX"])
        if mode == "Tiến độ":
            frame = project_rows(table("tien_do_san_xuat"), "drive_progress_project")
            show_table(frame, ["project_name", "order_id", "psx_code_raw", "psx_name", "item_description",
                               "delivery_status", "priority", "delivery_plan_raw"])
        elif mode == "Hạng mục PSX":
            frame = project_rows(table("psx_hang_muc"), "drive_psx_project")
            show_table(frame, ["project_name", "order_id", "psx_group_id", "psx_member_id",
                               "item_id", "item_name", "psx_quantity", "boq_quantity", "boq_unit", "status_raw"])
        elif mode == "Tracking PSX":
            frame = project_rows(table("tracking_psx"), "drive_tracking_project")
            show_table(frame, ["project_name", "order_id", "psx_id", "psx_name", "psx_date", "psx_quantity", "remark"])
        else:
            show_table(table("tien_do_lien_ket_psx"), ["project_key", "order_id", "psx_code", "source_line_id"])

    def demand_page():
        stage = st.radio("Nguồn nhu cầu", ["BOM phát hành", "Chiết tính"], horizontal=True)
        is_bom = stage == "BOM phát hành"
        frame = project_rows(table("bom_phat_hanh" if is_bom else "chiet_tinh_thanh_vien"), "drive_demand_project")
        query = st.text_input("Tìm theo mã vật tư hoặc nhóm PSX", key="drive_demand_query").strip()
        if query:
            frame = frame.loc[frame[["psx_group_id", "material_id"]].apply(
                lambda column: column.str.contains(query, case=False, regex=False, na=False)).any(axis=1)]
        st.caption(f"{len(frame):,} dòng · " + ("nhu cầu kho cần cấp" if is_bom else "nhu cầu dự kiến để chuẩn bị mua"))
        show_table(frame, ["project_name", "order_id", "psx_group_id", "psx_member_id", "material_id",
                           "material_name", "unit", "rate", "psx_quantity", "total_quantity", "entry_date",
                           "version", "factory_made", "eligible_for_review_totals", "source_file", "source_row"])

    def purchase_page():
        mode = st.radio("Theo dõi mua hàng", ["YCVT và PO", "Các lần nhận"], horizontal=True)
        if mode == "YCVT và PO":
            frame = project_rows(table("theo_doi_mua"), "drive_purchase_project")
            show_table(frame, ["project_name", "order_id", "request_id", "po_id", "material_id", "unit",
                               "requested_quantity", "stock_used_quantity", "to_buy_quantity", "received_reported",
                               "pending_reported", "supplier", "receipt_difference"])
        else:
            frame = project_rows(table("nhan_hang"), "drive_receipt_project")
            st.caption("Dòng thiếu ngày vẫn giữ lượng đã ghi nhận để đối chiếu lũy kế.")
            show_table(frame, ["project_name", "order_id", "request_id", "po_id", "material_id", "unit",
                               "received_date", "received_date_raw", "received_quantity", "source_row"])

    def quality_page():
        issue_data = issues_table()
        if issue_data is not None:
            actual = prepare_issues(issue_data)
            keys = ["material_id", "unit"]
            pairs = actual[keys].drop_duplicates()
            known = table("danh_muc_vat_tu")[keys].drop_duplicates()
            matched = len(pairs.merge(known, on=keys))
            st.write(f"Xuất kho có {matched:,}/{len(pairs):,} cặp mã–đơn vị khớp danh mục. "
                     f"{int(actual['duplicate_candidate'].sum()):,} dòng có ít nhất một dòng cùng nội dung.")
            st.caption("Dòng trùng nội dung được giữ để truy vết, vì bảng kê chưa có mã dòng ERP riêng.")
        source_counts = pd.DataFrame(manifest["audit_by_reason"].items(), columns=["Lý do", "Số ghi nhận"])
        for name, data in manifest["psx_group_matches"].items():
            label = "BOM" if name == "bom" else "Chiết tính"
            st.write(f"{label}: {data['matched_in_psx']:,}/{data['distinct_complete_keys']:,} khóa đầy đủ khớp PSX.")
        st.dataframe(source_counts, hide_index=True)
        mode = st.radio("Xem chi tiết", ["Đối chiếu khóa PSX", "Dòng cần rà soát"], horizontal=True)
        if mode == "Đối chiếu khóa PSX":
            st.dataframe(table("doi_chieu_khoa_psx"), hide_index=True, column_config=LABELS)
        else:
            reason = st.selectbox("Lý do cần kiểm tra", sorted(manifest["audit_by_reason"]))
            issues = table("dong_can_kiem_tra")
            issues = issues.loc[issues["reason"].eq(reason)]
            st.caption(f"Hiện tối đa 1.000 trên {len(issues):,} ghi nhận. CSV tải về chứa toàn bộ kết quả.")
            st.dataframe(issues.head(1000), hide_index=True, column_config=LABELS)
            st.download_button("Tải CSV rà soát", (folder / "dong_can_kiem_tra.csv").read_bytes(),
                               file_name="dong_can_kiem_tra.csv", mime="text/csv")

    def forecast_page():
        fresh = current and (not metadata.get("forecast_from_bundle") or metadata.get("issues_id") == issues_id)
        forecast_view(build_dir, metadata, fresh, issues_table())

    def experiment_page():
        candidates = (output / "benchmark_etl.csv", build_dir.parent / "benchmark_etl.csv")
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            st.info("Chưa có báo cáo benchmark. Chạy `python benchmark_etl.py` để tạo kết quả.")
            return
        frame = pd.read_csv(path)
        size_col, format_col = st.columns(2)
        size = size_col.selectbox("Số dòng", sorted(frame["rows"].unique()), format_func=lambda number: f"{number:,}")
        data_format = format_col.selectbox("Định dạng", sorted(frame["format"].unique()))
        selected = frame.loc[frame["rows"].eq(size) & frame["format"].eq(data_format)]
        st.bar_chart(selected, x="engine", y="total_seconds", x_label="Cấu hình", y_label="Trung vị (giây)")
        st.caption("Dữ liệu benchmark được phát sinh để đo cùng luồng đọc, làm sạch, nối bảng và tổng hợp tuần.")
        st.dataframe(selected[["engine", "input_files", "read_seconds", "clean_seconds", "join_seconds",
                               "weekly_seconds", "total_seconds", "repeats"]], hide_index=True)
        st.download_button("Tải kết quả thực nghiệm", path.read_bytes(), file_name="benchmark_etl.csv", mime="text/csv")

    dispatch_nav = st.Page(dispatch_page, title="Xuất kho", icon=":material/outbox:", url_path="xuat-kho")
    project_nav = st.Page(project_page, title="Vật tư công trình", icon=":material/inventory_2:", url_path="vat-tu-cong-trinh")
    forecast_nav = st.Page(forecast_page, title="Dự báo", icon=":material/monitoring:", url_path="du-bao")
    page = st.navigation({
        "": [st.Page(overview_page, title="Dashboard", icon=":material/dashboard:", default=True)],
        "Vận hành": [
            dispatch_nav, project_nav,
            st.Page(catalog_page, title="Danh mục vật tư", icon=":material/category:", url_path="danh-muc"),
            st.Page(inventory_page, title="Tồn kho", icon=":material/warehouse:", url_path="ton-kho"),
            st.Page(production_page, title="Tiến độ sản xuất", icon=":material/factory:", url_path="tien-do"),
            st.Page(demand_page, title="Chiết tính và BOM", icon=":material/list_alt:", url_path="chiet-tinh-bom"),
            st.Page(purchase_page, title="Mua và nhận hàng", icon=":material/local_shipping:", url_path="mua-nhan-hang"),
        ],
        "Phân tích": [
            st.Page(quality_page, title="Kiểm tra dữ liệu", icon=":material/fact_check:", url_path="kiem-tra-du-lieu"),
            forecast_nav,
            st.Page(experiment_page, title="Thực nghiệm Spark", icon=":material/speed:", url_path="thuc-nghiem"),
        ],
    }, position="sidebar", expanded=True)
    st.sidebar.divider()
    st.sidebar.markdown("**Quản lý vật tư nội thất**")
    st.sidebar.caption("Nguồn Drive · " + ("Parquet đã xử lý bằng Spark" if current else "CSV đã làm sạch"))
    st.title(page.title)
    page.run()
