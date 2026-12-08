from __future__ import annotations

import pandas as pd
import streamlit as st

from drive_dataset import DEFAULT_ISSUE_TYPES


ISSUE_LABELS = {
    "issue_date": "Ngày xuất", "document_type": "Loại chứng từ", "document_number": "Số phiếu",
    "material_id": "Mã vật tư", "material_name": "Tên vật tư", "unit": "ĐVT", "quantity": "SL xuất",
    "warehouse_id": "Kho", "project_id": "Mã công trình", "project_name": "Công trình", "source_sheet": "Sheet",
    "source_row": "Dòng Excel", "duplicate_candidate": "Có dòng cùng nội dung", "source_file": "Tệp nguồn",
    "documents": "Số phiếu", "issue_rows": "Dòng chi tiết",
}
DETAIL_COLUMNS = ["issue_date", "document_type", "document_number", "material_id", "material_name", "unit", "quantity",
                  "warehouse_id", "project_id", "project_name", "duplicate_candidate", "source_sheet", "source_row"]
VOUCHER_KEY = ["document_type", "issue_date", "document_number"]


def display_quantity(value):
    return f"{value:,.4f}".rstrip("0").rstrip(".")


@st.cache_data(show_spinner=False)
def prepare_issues(frame):
    result = frame.copy()
    result["issue_date"] = pd.to_datetime(result["issue_date"], errors="coerce")
    result["quantity"] = pd.to_numeric(result["quantity"], errors="coerce")
    result["duplicate_candidate"] = result["duplicate_candidate"].astype("string").str.lower().eq("true").fillna(False)
    for field in ("warehouse_id", "project_id", "project_name", "material_name"):
        result[field] = result[field].fillna("")
    return result.dropna(subset=["issue_date", "quantity"])


def draw_issue_trend(frame, selected_material):
    weekly_start = frame["issue_date"].dt.to_period("W-SUN").dt.start_time
    if selected_material:
        weekly = frame.groupby(weekly_start)["quantity"].sum().reset_index(name="Số lượng")
        label = f"SL xuất theo tuần ({frame['unit'].iloc[0]})"
    else:
        weekly = frame.groupby(weekly_start).size().reset_index(name="Số lượng")
        label = "Dòng chứng từ theo tuần"
    weekly = weekly.rename(columns={"issue_date": "Tuần bắt đầu"})
    st.bar_chart(weekly, x="Tuần bắt đầu", y="Số lượng", y_label=label, height=235)


def issue_view(frame, forecast_page=None):
    if frame is None or frame.empty:
        st.info("Chưa có bảng kê phiếu xuất. Nhập Excel bằng `import_issues.py` để tra cứu các giao dịch.")
        return
    frame = prepare_issues(frame)
    if frame.empty:
        st.info("Chưa có dòng phiếu xuất có ngày và số lượng hợp lệ.")
        return
    start, end = frame["issue_date"].min().date(), frame["issue_date"].max().date()
    st.caption(f"Bảng kê ERP từ {start:%d/%m/%Y} đến {end:%d/%m/%Y} · Chọn mã vật tư để xem số lượng theo đúng ĐVT.")
    dates, classes, projects, warehouses = st.columns([3, 2, 3, 2])
    period = dates.date_input("Khoảng ngày xuất", value=(start, end), min_value=start, max_value=end,
                              format="DD/MM/YYYY", key="issue_period")
    all_classes = sorted(frame["document_type"].unique())
    kinds = classes.multiselect("Loại chứng từ", all_classes,
                                default=[kind for kind in DEFAULT_ISSUE_TYPES if kind in all_classes],
                                placeholder="Tất cả loại", key="issue_kinds")
    if len(period) != 2:
        st.info("Chọn ngày bắt đầu và ngày kết thúc để xem kết quả.")
        return
    filtered = frame.loc[frame["issue_date"].between(pd.Timestamp(period[0]), pd.Timestamp(period[1]))]
    if kinds:
        filtered = filtered.loc[filtered["document_type"].isin(kinds)]

    project_names = (filtered[["project_id", "project_name"]].drop_duplicates("project_id")
                     .set_index("project_id")["project_name"])
    project = projects.selectbox("Công trình", sorted(project_names.index), index=None, placeholder="Tất cả công trình",
                                 format_func=lambda key: f"{project_names[key]} · {key}" if key else "Chưa ghi mã")
    if project is not None:
        filtered = filtered.loc[filtered["project_id"].eq(project)]
    warehouse = warehouses.selectbox("Kho xuất", sorted(filtered["warehouse_id"].unique()), index=None,
                                     placeholder="Tất cả kho", format_func=lambda key: key or "Chưa ghi mã")
    if warehouse is not None:
        filtered = filtered.loc[filtered["warehouse_id"].eq(warehouse)]

    options = (filtered[["material_id", "material_name", "unit"]].drop_duplicates(["material_id", "unit"])
               .set_index(["material_id", "unit"])["material_name"])
    item = st.selectbox("Mã vật tư và đơn vị", sorted(options.index), index=None,
                        placeholder="Gõ mã hoặc tên vật tư để xem lượng xuất",
                        format_func=lambda key: f"{key[0]} · {options[key]} · {key[1]}")
    if item is not None:
        filtered = filtered.loc[filtered["material_id"].eq(item[0]) & filtered["unit"].eq(item[1])]
        st.session_state["material_from_dispatch"] = item
        if forecast_page is not None:
            st.page_link(forecast_page, label="Xem dự báo của mã đang chọn", icon=":material/monitoring:")
    if filtered.empty:
        st.info("Không có dòng phiếu xuất trong bộ lọc này.")
        return

    metrics = st.columns(4)
    label, total = ("Tổng SL xuất", f"{display_quantity(filtered['quantity'].sum())} {item[1]}") if item else (
        "Mã vật tư", f"{filtered['material_id'].nunique():,}")
    metrics[0].metric(label, total)
    metrics[1].metric("Phiếu xuất", f"{len(filtered[VOUCHER_KEY].drop_duplicates()):,}")
    metrics[2].metric("Kho có mã", f"{filtered['warehouse_id'].replace('', pd.NA).nunique():,}")
    metrics[3].metric("Công trình có mã", f"{filtered['project_id'].replace('', pd.NA).nunique():,}")
    trend, distribution = st.columns([3, 2])
    with trend.container(border=True):
        st.subheader("Lịch sử xuất theo tuần")
        draw_issue_trend(filtered, item is not None)
    with distribution.container(border=True):
        st.subheader("Kho đã cấp vật tư")
        source = filtered.assign(Kho=filtered["warehouse_id"].replace("", "Chưa ghi mã"))
        count = source.groupby("Kho")["quantity"]
        by_warehouse = (count.sum() if item else count.size()).reset_index(name="Số lượng")
        st.bar_chart(by_warehouse, x="Kho", y="Số lượng", horizontal=True, height=235,
                     y_label=f"SL xuất ({item[1]})" if item else "Dòng chứng từ")
    if item is not None:
        by_project = filtered.groupby(["project_id", "project_name", "warehouse_id", "unit"], as_index=False).agg(
            quantity=("quantity", "sum"), issue_rows=("issue_id", "size"),
        ).sort_values("quantity", ascending=False)
        st.subheader("Đã xuất cho công trình nào")
        st.dataframe(by_project, hide_index=True, column_config=ISSUE_LABELS)

    flagged = int(filtered["duplicate_candidate"].sum())
    st.subheader("Chi tiết phiếu xuất")
    if flagged:
        st.caption(f"{flagged:,} dòng có nội dung trùng một dòng khác. Số liệu giữ đủ từng dòng nguồn để đối chiếu.")
    data = filtered.sort_values(["issue_date", "source_row"], ascending=[False, True])[DETAIL_COLUMNS]
    st.dataframe(data, hide_index=True, column_config=ISSUE_LABELS, height=340)
    st.download_button("Tải phiếu xuất đã lọc", data.to_csv(index=False).encode("utf-8-sig"),
                       file_name="phieu_xuat_da_loc.csv", mime="text/csv")


def project_dispatch(frame, project_key, warehouse=None):
    scope = frame.loc[frame["project_key"].eq(project_key) & frame["project_id"].ne("")]
    ids = scope["project_id"].unique()
    if len(ids) != 1 or frame.loc[frame["project_id"].isin(ids), "project_key"].nunique() != 1:
        return scope.iloc[:0]
    scope = scope.loc[scope["document_type"].isin(DEFAULT_ISSUE_TYPES)]
    return scope if warehouse is None else scope.loc[scope["warehouse_id"].eq(warehouse)]


def show_project_dispatch(frame, project_key, warehouse, material=None):
    if frame is None:
        return
    with st.expander("Phiếu xuất thực tế cho công trình"):
        frame = project_dispatch(prepare_issues(frame), project_key, warehouse)
        if frame.empty:
            st.info("Chưa có phiếu PX khớp duy nhất theo công trình và kho đang xem.")
            return
        start, end = frame["issue_date"].min(), frame["issue_date"].max()
        st.caption(f"Phiếu PX từ {start:%d/%m/%Y} đến {end:%d/%m/%Y}. Số xuất theo cả công trình. "
                   "Cần khóa PSX hoặc số ĐH trên phiếu xuất để phân bổ cho từng nhóm.")
        focus = material is not None and st.toggle("Chỉ xem vật tư đang chọn", key="project_dispatch_focus")
        if focus:
            frame = frame.loc[frame["material_id"].eq(material.material_id) & frame["unit"].eq(material.unit)]
            if frame.empty:
                st.info("Chưa thấy phiếu PX cho mã và đơn vị vật tư đang chọn trong phạm vi này.")
                return
            st.metric(f"Đã xuất mã {material.material_id}", f"{display_quantity(frame['quantity'].sum())} {material.unit}")
        summary = frame.groupby(["material_id", "unit", "warehouse_id"], as_index=False).agg(
            quantity=("quantity", "sum"), issue_rows=("issue_id", "size"),
        )
        st.dataframe(summary, hide_index=True, column_config=ISSUE_LABELS)
        if focus:
            st.dataframe(frame[DETAIL_COLUMNS].sort_values("issue_date", ascending=False), hide_index=True,
                         column_config=ISSUE_LABELS)
