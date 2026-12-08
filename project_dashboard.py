from __future__ import annotations

import pandas as pd
import streamlit as st

from issue_dashboard import show_project_dispatch
from project_materials import (FILES, STATUS_LABELS, project_purchase_plan, purchase_lines, resolve_project_demand)


LABELS = {
    "order_id": "Số ĐH", "material_id": "Mã vật tư", "material_name": "Tên vật tư", "unit": "ĐVT",
    "priority": "Ưu tiên", "tracked_demand": "Nhu cầu PSX đang xem", "order_open_demand": "Nhu cầu đang mở của ĐH",
    "bom_quantity": "Theo BOM", "estimated_quantity": "Theo chiết tính", "requested_quantity": "SL yêu cầu",
    "to_buy_quantity": "SL cần mua theo YCVT", "ordered_quantity": "Đã đặt theo PO", "received_quantity": "Đã về",
    "incoming_quantity": "Chưa về theo PO", "stock_used_quantity": "Đã lấy từ tồn (SDTK)",
    "stock_quantity": "Tồn theo báo cáo kho", "stock_note": "Ghi chú SDTK", "stock_date": "Ngày chốt tồn",
    "receipt_gap": "Còn cần về (tạm tính)", "gap_after_incoming": "Chưa được PO bù (tạm tính)",
    "follow_up": "Việc cần kiểm tra", "psx_group_id": "Nhóm PSX", "progress_status": "Tiến độ",
    "demand_source": "Nguồn nhu cầu", "result": "Kết quả đối chiếu", "request_id": "Số YCVT", "po_id": "Số PO",
    "pending_reported": "SL chưa về ghi trong file", "need_date_raw": "Ngày cần theo hồ sơ", "supplier": "Nhà cung cấp",
    "purchase_progress": "Tiến độ theo dõi mua", "purchase_status": "Xử lý dòng nguồn", "source_sheet": "Sheet",
    "source_row": "Dòng Excel",
}


@st.cache_data(show_spinner=False)
def load_demand(*frames):
    return resolve_project_demand(*frames)


@st.cache_data(show_spinner=False)
def load_purchase(purchase, quality):
    return purchase_lines(purchase, quality)


def show_progress(scopes):
    short_labels = STATUS_LABELS | {"chưa đồng bộ": "Đang giao", "hủy": "Hủy", "đã đồng bộ": "Đã đồng bộ"}
    counts = (scopes["progress_status"].replace("", "Chưa xác định").replace(short_labels)
              .value_counts().rename_axis("Tiến độ").reset_index(name="Nhóm PSX"))
    st.bar_chart(counts, x="Tiến độ", y="Nhóm PSX", horizontal=True, height=265)


def show_material(row):
    indicators = {"tracked_demand": "Nhu cầu đã lọc", "ordered_quantity": "Đã đặt theo PO", "received_quantity": "Đã về",
                  "incoming_quantity": "Chưa về theo PO", "stock_used_quantity": "Lấy từ tồn", "stock_quantity": "Tồn báo cáo",
                  "receipt_gap": "Còn cần về (*)"}
    values = pd.DataFrame({"Số lượng": row.reindex(indicators).to_numpy(), "Chỉ tiêu": list(indicators.values())}).dropna()
    if not values.empty:
        values["Số lượng"] = values["Số lượng"].astype(float)
        st.bar_chart(values, x="Chỉ tiêu", y="Số lượng", horizontal=True, height=265, y_label=f"Số lượng ({row['unit']})")


def render_project_plan(table, inventory, issues=None):
    demand, audit, project_names = load_demand(*(table(name.removesuffix(".csv")) for name in FILES[:-1]))
    if audit.empty:
        st.info("Chưa có nhóm PSX để lập kế hoạch vật tư.")
        return

    st.subheader("Kế hoạch vật tư theo tiến độ PSX")
    project_col, status_col, order_col, warehouse_col = st.columns([4, 3, 2, 2])
    with_demand = set(demand["project_key"])
    projects = sorted(audit["project_key"].unique(), key=lambda key: (key not in with_demand, key))
    project = project_col.selectbox("Công trình", projects, format_func=lambda key: project_names.get(key, key),
                                    key="project_plan_project")
    scopes = audit.loc[audit["project_key"].eq(project)]
    status = status_col.selectbox("Tiến độ PSX", list(STATUS_LABELS), index=None, placeholder="Tất cả đang mở",
                                  format_func=STATUS_LABELS.__getitem__)
    order = order_col.selectbox("Số ĐH", sorted(scopes["order_id"].unique()), index=None, placeholder="Tất cả đơn")
    warehouse = None
    if inventory is not None:
        warehouse = warehouse_col.selectbox("Kho đối chiếu", sorted(inventory["warehouse_id"].unique()), index=None,
                                            placeholder="Chọn kho")

    if order is not None:
        scopes = scopes.loc[scopes["order_id"].eq(order)]
    project_scopes = scopes
    if status is not None:
        scopes = scopes.loc[scopes["progress_status"].str.split(" / ").map(lambda values: status in values)]
    else:
        scopes = scopes.loc[scopes["result"].ne("Đã đóng")]
    if status is not None and not scopes.empty:
        groups = list(scopes[["order_id", "psx_group_id"]].itertuples(index=False, name=None))
        group = st.selectbox("Nhóm PSX", groups, index=None, placeholder="Tất cả nhóm theo tiến độ đang chọn",
                             format_func=lambda key: f"{key[1]} · ĐH {key[0]}")
        if group is not None:
            scopes = scopes.loc[scopes["order_id"].eq(group[0]) & scopes["psx_group_id"].eq(group[1])]
    project_purchase = load_purchase(table("theo_doi_mua"), table("dong_can_kiem_tra"))
    project_purchase = project_purchase.loc[project_purchase["project_key"].eq(project)]
    plan = project_purchase_plan(demand.loc[demand["project_key"].eq(project)], project_purchase, scopes)
    plan = plan.loc[plan["tracked_demand"].gt(0)]
    if warehouse is not None:
        stock = inventory.loc[inventory["warehouse_id"].eq(warehouse), ["material_id", "unit", "stock_quantity"]]
        plan = plan.merge(stock, on=["material_id", "unit"], how="left", validate="many_to_one")
        date = pd.to_datetime(inventory["stock_date"], errors="coerce").max()
        st.caption(f"Kho {warehouse} · Ngày chốt tồn {date:%d/%m/%Y}" if pd.notna(date)
                   else f"Kho {warehouse} · Ngày chốt tồn chưa xác nhận")

    kpis = st.columns(3)
    kpis[0].metric("Nhóm PSX theo bộ lọc", f"{len(scopes):,}")
    kpis[1].metric("Mã vật tư có nhu cầu", f"{plan['material_id'].nunique():,}")
    kpis[2].metric("Dòng còn cần về (tạm tính)", f"{plan['receipt_gap'].gt(0).sum():,}")

    progress_panel, material_panel = st.columns([1, 1])
    with progress_panel.container(border=True):
        st.subheader("Tiến độ các nhóm PSX")
        show_progress(project_scopes)
        st.caption("Đếm theo nhóm trong công trình và số ĐH đang chọn.")
    with material_panel.container(border=True):
        st.subheader("Nhu cầu, hàng đặt và tồn")
        if not plan.empty:
            labels = plan["material_id"] + " · " + plan["material_name"].fillna("") + " · " + plan["unit"] + " · ĐH " + plan["order_id"]
            item = st.selectbox("Vật tư để xem biểu đồ và chứng từ", plan.index, format_func=labels.__getitem__)
            show_material(plan.loc[item])
        else:
            st.info("Chưa có dòng nhu cầu hợp lệ cho bộ lọc này. Xem trạng thái liên kết PSX bên dưới.")

    material = None
    if not plan.empty:
        st.subheader("Đối chiếu nhu cầu và mua hàng")
        st.caption("Đã đặt dùng SL cần mua trên dòng có PO. Hàng đã về và đang về tính theo cả số ĐH và mã vật tư. "
                   "Khi lọc PSX, chúng vẫn đối chiếu với nhu cầu đang mở của cả ĐH trong phạm vi tính được.")
        st.caption("(*) Còn cần về tạm tính = nhu cầu đang mở − đã về − SDTK có số lượng. "
                   "Chưa được PO bù trừ thêm lượng chưa về theo PO. Ô trống là chưa đủ dữ liệu. "
                   "Hàng đã về là lũy kế, có thể đã dùng cho hạng mục khác. Lượng đã dùng thực tế cần phiếu xuất kho.")
        columns = ["order_id", "material_id", "unit", "priority", "tracked_demand", "order_open_demand",
                   "ordered_quantity", "received_quantity", "incoming_quantity", "stock_used_quantity",
                   *(["stock_quantity"] if warehouse is not None else []), "receipt_gap", "gap_after_incoming",
                   "follow_up", "bom_quantity", "estimated_quantity", "material_name", "unquantified_stock"]
        labels = LABELS | {"unquantified_stock": "Dòng SDTK thiếu số lượng"}
        action = st.selectbox("Việc cần kiểm tra", sorted(plan["follow_up"].unique()), index=None,
                              placeholder="Tất cả việc")
        relevant = plan if action is None else plan.loc[plan["follow_up"].eq(action)]
        st.dataframe(relevant[columns], hide_index=True, column_config=labels)
        st.download_button("Tải kế hoạch vật tư", relevant[columns].to_csv(index=False).encode("utf-8-sig"),
                           file_name="ke_hoach_vat_tu.csv", mime="text/csv")
        material = plan.loc[item]
        with st.expander("Chứng từ mua của vật tư đang xem"):
            match = (project_purchase["order_id"].eq(material.order_id) & project_purchase["material_id"].eq(material.material_id)
                     & project_purchase["unit"].eq(material.unit))
            if not match.any():
                st.info("Chưa khớp dòng theo dõi mua theo số ĐH, mã vật tư và đơn vị.")
            else:
                chart_fields = ["request_id", "po_id", "requested_quantity", "to_buy_quantity", "ordered_quantity",
                                "received_quantity", "incoming_quantity", "pending_reported", "stock_used_quantity", "stock_note",
                                "need_date_raw", "supplier", "purchase_progress", "purchase_status", "source_sheet", "source_row"]
                st.dataframe(project_purchase.loc[match, chart_fields], hide_index=True, column_config=LABELS)

    show_project_dispatch(issues, project, warehouse, material)
    with st.expander("Nhóm PSX trong phạm vi đang xem"):
        st.dataframe(scopes.drop(columns="project_key"), hide_index=True, column_config=LABELS)
