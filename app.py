from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from planning import purchase_scenario

ROOT = Path(__file__).resolve().parent
OUTPUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "outputs"
KEYS = ["material_id", "unit"]

st.set_page_config(page_title="Dự báo vật tư nội thất", page_icon="📦", layout="wide")
st.html("""
<style>
    [data-testid="stTabs"] [role="tablist"] {
        position: sticky;
        top: 3.75rem;
        z-index: 3;
        background: var(--st-background-color, Canvas);
        padding-block-start: 0.35rem;
    }
</style>
""")


@st.cache_data(show_spinner=False)
def read_table(path, modified, dates):
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
        for column in dates:
            frame[column] = pd.to_datetime(frame[column])
        return frame
    return pd.read_csv(path, dtype={"material_id": str, "unit": str}, parse_dates=list(dates))


def read(name, parse_dates=()):
    path = OUTPUT / name
    parquet = path.with_suffix(".parquet")
    if parquet.is_file():
        path = parquet
    return read_table(path, path.stat().st_mtime_ns, tuple(parse_dates))


def for_material(frame, key):
    return frame.loc[frame["material_id"].eq(key[0]) & frame["unit"].eq(key[1])]


def clear_catalog_query():
    st.session_state["catalog_query"] = None


def clear_catalog_filters():
    clear_catalog_query()
    st.session_state["catalog_column"] = "all"


st.title("Dự báo nhu cầu vật tư nội thất")
try:
    meta = json.loads((OUTPUT / "metadata.json").read_text(encoding="utf-8"))
    history = read("weekly_demand.csv", parse_dates=["week"])
    forecast = read("forecast.csv", parse_dates=["week"])
    events = read("demand_events.csv")
except (FileNotFoundError, ValueError) as error:
    st.info("Chạy `python run.py` để tạo bộ kết quả rồi tải lại trang.")
    st.caption(str(error))
    st.stop()

source = {
    "issues": "Lịch sử xuất kho",
    "synthetic_issues": "Lịch sử xuất kho mô phỏng từ BOM",
    "bom": "Nhu cầu kế hoạch theo BOM",
}[meta["source"]]
st.caption(f"{source} · Dữ liệu từ {meta['source_first']} đến {meta['source_last']}")
if meta["source"] == "bom":
    st.info("Biểu đồ lịch sử dùng tổng định mức theo ngày nhập BOM. Sai số được chấm trên dữ liệu kế hoạch.")
elif meta["source"] == "synthetic_issues":
    if meta.get("synthetic_issue_counts", {}).get("synthetic_catalog"):
        st.info("Lịch sử 800 mã được mô phỏng bằng dạng biến động theo tuần tham chiếu từ BOM "
                "và mức lượng giả định. Dự báo và sai số phản ánh bộ dữ liệu mô phỏng.")
    else:
        st.info("Lượng xuất và ngày giao dịch được mô phỏng từ BOM. Dự báo và sai số phản ánh bộ dữ liệu mô phỏng.")

catalog = (
    events.sort_values("event_date", ascending=False)
    .groupby(KEYS, as_index=False)[["material_name", "material_group"]].first()
)
catalog["material_group"] = catalog["material_group"].fillna("Chưa phân nhóm")
catalog["material_name"] = catalog["material_name"].fillna(catalog["material_id"])
catalog = forecast[KEYS].drop_duplicates().merge(catalog, on=KEYS, how="left")
with st.sidebar:
    st.caption(f"Bộ lọc dự báo · {len(catalog)} chuỗi vật tư–đơn vị")
    groups = sorted(catalog["material_group"].dropna().unique())
    group = st.selectbox("Nhóm vật tư", [None, *groups], format_func=lambda value: value or "Tất cả")
    filtered = catalog if group is None else catalog.loc[catalog["material_group"].eq(group)]
    labels = {
        (row.material_id, row.unit): f"{row.material_name} · {row.material_id} ({row.unit})"
        for row in filtered.sort_values(["material_name", "unit"]).itertuples()
    }
    key = st.selectbox("Vật tư", list(labels), format_func=labels.__getitem__)

trend, catalog_tab, quality, plan_tab, experiment = st.tabs(
    ["Lịch sử và dự báo", "Danh mục vật tư", "Đánh giá mô hình", "Kế hoạch sản xuất", "Thực nghiệm xử lý"]
)
with trend:
    past = for_material(history, key).set_index("week")["quantity"].rename("Lịch sử")
    names = {"RandomForest": "Random Forest", "XGBoost": "XGBoost", "Mean4": "Trung bình 4 tuần"}
    methods = {"Tự động": None, **{label: code for code, label in names.items()}}
    method_path = OUTPUT / "forecast_by_method.csv"
    candidates = meta.get("candidate_methods", ["Mean4", "RandomForest"]) if method_path.is_file() else []
    choice = st.selectbox("Phương pháp dự báo", ["Tự động", *(names[code] for code in candidates)])
    method = methods[choice]
    available = forecast
    if method:
        variants = read("forecast_by_method.csv", parse_dates=["week"])
        available = variants.loc[variants["model"].eq(method)]
    future = for_material(available, key).sort_values("week")
    full = future.loc[~future["partial_week"]]
    st.subheader(labels[key])
    first, second, third = st.columns(3)
    first.metric("Tuần gần nhất đã đầy đủ", f"{past.iloc[-1]:,.2f} {key[1]}")
    second.metric(f"Tổng dự báo {len(full)} tuần tới", f"{full['prediction'].sum():,.2f} {key[1]}")
    method_used = future["model"].iloc[0]
    third.metric("Phương pháp", names.get(method_used, method_used))
    if method is None:
        st.caption("Tự động dùng phương pháp có MAE thấp nhất trên giai đoạn chọn mô hình của đơn vị đo này.")
    line = future.set_index("week")["prediction"].rename("Dự báo").copy()
    line.loc[past.index[-1]] = past.iloc[-1]
    chart = pd.concat([past, line], axis=1).sort_index()
    st.line_chart(chart, x_label="Tuần bắt đầu", y_label=f"Lượng ({key[1]})")
    if future["partial_week"].any():
        st.caption("Dòng tuần dở dang là ước tính cả tuần và nằm ngoài tổng dự báo các tuần tới.")
    display = future.assign(
        week=future["week"].dt.strftime("%d/%m/%Y"),
        model=future["model"].replace(names),
        partial_week=future["partial_week"].map({True: "Ước tính tuần dở dang", False: "Tuần tương lai"}),
    )[["week", "prediction", "model", "partial_week"]]
    st.dataframe(display, hide_index=True, column_config={
        "week": "Tuần bắt đầu", "prediction": st.column_config.NumberColumn("Lượng dự báo", format="%.2f"),
        "model": "Phương pháp", "partial_week": "Loại kỳ",
    })
    st.download_button("Tải dự báo vật tư", future.to_csv(index=False).encode("utf-8-sig"),
                       file_name="du_bao_vat_tu.csv", mime="text/csv")

with catalog_tab:
    inventory = read("materials.csv").copy()
    inventory["has_forecast"] = inventory["material_id"].isin(forecast["material_id"])
    inventory["has_history"] = inventory["material_id"].isin(events["material_id"])
    st.subheader(f"Danh mục gồm {inventory['material_id'].nunique():,} mã vật tư")
    count = inventory.loc[inventory["has_forecast"], "material_id"].nunique()
    st.write(f"{count} mã trong danh mục hiện có dự báo.")
    st.caption("Trạng thái liên kết được kiểm tra theo mã vật tư. Dự báo vẫn tách riêng theo đơn vị đo.")
    text_columns = {
        "material_id": "Mã vật tư", "material_name": "Tên vật tư", "unit": "Đơn vị",
        "material_group": "Nhóm", "specification": "Quy cách", "supplier": "Nhà cung cấp",
    }
    status_columns = {
        "has_bom": "Có trong BOM", "has_history": "Có lịch sử", "has_forecast": "Có dự báo",
    }
    column_labels = {**text_columns, **status_columns}
    scope, search, reset = st.columns([2, 5, 2], vertical_alignment="bottom")
    field = scope.selectbox(
        "Lọc theo cột", ["all", *column_labels], key="catalog_column",
        format_func=lambda value: column_labels.get(value, "Tất cả cột"),
        on_change=clear_catalog_query,
    )
    material_suggestions = inventory["material_id"].fillna("") + " · " + inventory["material_name"].fillna("")
    if field == "all":
        options = sorted(material_suggestions.unique(), key=str.casefold)
    elif field in status_columns:
        options = ["Có", "Không"]
    else:
        options = sorted(inventory[field].dropna().astype(str).loc[lambda values: values.ne("")].unique(),
                         key=str.casefold)
    query = search.selectbox(
        "Tìm vật tư" if field == "all" else "Giá trị cần lọc",
        options, index=None, key="catalog_query",
        placeholder="Gõ từ khóa hoặc chọn gợi ý" if field not in status_columns else "Chọn Có hoặc Không",
        accept_new_options=field not in status_columns,
    )
    reset.button("Xóa bộ lọc", on_click=clear_catalog_filters)
    if query and query.strip():
        if field in status_columns:
            inventory = inventory.loc[inventory[field].eq(query == "Có")]
        elif field == "all" and query in options:
            inventory = inventory.loc[material_suggestions.eq(query)]
        elif field != "all" and query in options:
            inventory = inventory.loc[inventory[field].eq(query)]
        else:
            columns = list(text_columns) if field == "all" else [field]
            matches = inventory[columns].apply(
                lambda values: values.str.contains(query.strip(), case=False, regex=False, na=False)
            )
            inventory = inventory.loc[matches.any(axis=1)]
        st.caption(f"Tìm thấy {len(inventory):,} dòng.")
        if inventory.empty:
            st.info("Không tìm thấy vật tư phù hợp.")
    st.dataframe(inventory, hide_index=True, column_config=column_labels)

with quality:
    st.subheader("Kiểm tra trên các tuần giữ lại")
    st.caption(f"Tuần bắt đầu từ {meta['holdout_start']} đến {meta['holdout_end']} · "
               f"{meta['holdout_scored_rows']}/{meta['holdout_rows']} cặp vật tư–tuần có dự báo.")
    series = for_material(read("series_metrics.csv"), key)
    if series.empty:
        st.info("Vật tư này chưa đủ lịch sử tại thời điểm kiểm tra.")
    else:
        columns = ["model", "MAE", "RMSE", "MAPE", "observations", "mape_observations"]
        st.dataframe(series[[name for name in columns if name in series]], hide_index=True)
    holdout = for_material(read("holdout_predictions.csv", parse_dates=["week"]), key)
    observed_label = "Quan sát mô phỏng" if meta["source"] == "synthetic_issues" else "Lượng quan sát"
    observations = holdout.drop_duplicates("week").set_index("week")["quantity"].rename(observed_label)
    comparison = holdout.loc[holdout["model"].isin(candidates)].pivot(
        index="week", columns="model", values="prediction"
    ).rename(columns=names).join(observations, how="outer").sort_index()
    if not comparison.empty:
        st.line_chart(comparison, x_label="Tuần giữ lại", y_label=f"Lượng ({key[1]})")
    frequency_path = OUTPUT / "frequency_metrics.csv"
    if frequency_path.is_file():
        st.subheader("Sai số theo tần suất xuất")
        st.caption("Chuỗi xuất đều có phát sinh ở ít nhất 75% số tuần trước tập kiểm tra. "
                   "Phân nhóm dùng lịch sử trước kiểm tra.")
        st.dataframe(read("frequency_metrics.csv"), hide_index=True)
        metrics = read("series_metrics.csv")
        scores = metrics.pivot(index=KEYS, columns="model", values="MAE")
        tree_best = scores[["RandomForest", "XGBoost"]].min(axis=1)
        flagged = scores.loc[tree_best.gt(scores["Mean4"]), ["Mean4", "RandomForest", "XGBoost"]].reset_index()
        flagged = flagged.loc[flagged["unit"].eq(key[1])]
        st.download_button(
            f"Tải danh sách vật tư nên rà soát ({key[1]})",
            flagged.to_csv(index=False).encode("utf-8-sig"), file_name="vat_tu_can_ra_soat.csv", mime="text/csv",
            help="Các mã cùng đơn vị mà cả hai mô hình cây có MAE cao hơn Trung bình 4 tuần.",
        )
    st.subheader("Sai số theo đơn vị")
    st.dataframe(read("holdout_metrics.csv"), hide_index=True)
    st.caption("Selected là phương pháp chọn theo MAE của từng đơn vị trên tập chọn mô hình trước đó. "
               "MAPE tính theo phần trăm trên các tuần có lượng thực dương.")
    st.write(f"{meta['catalog_matched_events']}/{meta['events']} dòng nhu cầu khớp danh mục theo mã và đơn vị. "
             f"{meta['rejected_events']} dòng nhu cầu bị loại.")
    st.dataframe(pd.DataFrame(
        [{"Trạng thái ghép PSX": status, "Số cặp": count} for status, count in meta["psx_link_counts"].items()]
    ), hide_index=True)

with plan_tab:
    work_items = read("work_items.csv")
    links = read("psx_links.csv")
    st.subheader("Danh mục hạng mục PSX")
    st.caption(f"{len(work_items):,} dòng từ danh mục hạng mục PSX nguồn.")
    st.dataframe(work_items, hide_index=True, column_config={
        "item_id": "Mã hạng mục", "psx_id": "Mã PSX", "factory_id": "Mã nhà máy",
        "item_name": "Tên hạng mục", "ordered_quantity": "Số lượng đặt",
    })
    st.subheader("Đối chiếu mã PSX với BOM")
    st.caption(f"{int(links['status'].eq('matched').sum()):,}/{len(links):,} cặp đơn–PSX trong BOM "
               "khớp duy nhất với danh mục hạng mục.")
    if "psx_audit" in meta:
        audit = meta["psx_audit"]
        st.write(f"Khớp duy nhất theo mã gốc: {audit['raw_unique']:,}. "
                 f"Sau chuẩn hóa: {audit['normalized_unique']:,}.")
        st.dataframe(pd.DataFrame(audit["reasons"].items(), columns=["Lý do", "Số cặp"]), hide_index=True)
    st.download_button("Tải kết quả đối chiếu PSX", (OUTPUT / "psx_links.csv").read_bytes(),
                       file_name="doi_chieu_psx.csv", mime="text/csv")
    if "psx_schedule" in meta:
        schedule = meta["psx_schedule"]
        st.subheader("Nhu cầu định mức theo lịch PSX đã đối chiếu")
        st.caption(f"{schedule['statuses'].get('matched', 0)}/{schedule['lines']} dòng lịch có liên kết hợp lệ.")
        plan = read("order_material_plan.csv", parse_dates=["week"])
        material_plan = for_material(plan, key)
        st.dataframe(material_plan, hide_index=True)
        plan_totals = material_plan.groupby("week")["planned_quantity"].sum().astype(float).rename("Nhu cầu PSX")
        common = plan_totals.to_frame().join(future.set_index("week")["prediction"].rename("Dự báo lượng xuất"),
                                            how="inner")
        if not common.empty:
            st.line_chart(common, x_label="Tuần", y_label=f"Lượng ({key[1]})")
            st.caption("Hai đường có thể phản ánh cùng nhu cầu. Đối chiếu theo tuần và đơn vị.")
        st.download_button("Tải đối chiếu lịch PSX", (OUTPUT / "psx_schedule_audit.csv").read_bytes(),
                           file_name="doi_chieu_lich_psx.csv", mime="text/csv")
        st.download_button("Tải nhu cầu theo lịch PSX", (OUTPUT / "order_material_plan.csv").read_bytes(),
                           file_name="ke_hoach_psx.csv", mime="text/csv")
    elif "orders" not in meta:
        st.info("Để tính nhu cầu theo tuần từ PSX, cần liên kết đúng từng hạng mục với BOM "
                "và bổ sung ngày sản xuất dự kiến cùng trạng thái.")
    else:
        order_info = meta["orders"]
        st.subheader("Nhu cầu định mức của đơn đang mở")
        origin = " mô phỏng" if order_info["synthetic"] else ""
        st.caption(f"{order_info['orders']} đơn{origin} · {order_info['lines']} dòng sản phẩm · "
                   f"{order_info['matches'].get('matched', 0)} dòng ghép được với BOM")
        plan = read("order_material_plan.csv", parse_dates=["week"])
        if plan.empty:
            st.info("Chưa có nhu cầu định mức từ đơn đang mở có BOM phù hợp.")
        else:
            plan_keys = list(plan[KEYS].drop_duplicates().sort_values(KEYS).itertuples(index=False, name=None))
            plan_labels = {labels.get(pair, f"{pair[0]} ({pair[1]})"): pair for pair in plan_keys}
            plan_choice = st.selectbox("Vật tư trong kế hoạch", list(plan_labels),
                                       index=plan_keys.index(key) if key in plan_keys else 0)
            plan_key = plan_labels[plan_choice]
            selected_plan = for_material(plan, plan_key)
            st.dataframe(selected_plan[["week", "supply_type", "planned_quantity", "order_lines"]],
                         hide_index=True, column_config={
                             "week": "Tuần bắt đầu", "supply_type": "VT / gia công",
                             "planned_quantity": f"Nhu cầu ({plan_key[1]})", "order_lines": "Dòng đơn",
                         })
        st.caption("Nhu cầu định mức tổng theo tuần dự kiến sản xuất, trước khi trừ lượng đã xuất và tồn kho.")
        st.download_button("Tải kế hoạch toàn bộ vật tư", (OUTPUT / "order_material_plan.csv").read_bytes(),
                           file_name="ke_hoach_vat_tu.csv", mime="text/csv")
    st.subheader("Mô phỏng rà soát mua hàng")
    st.caption(f"{labels[key]} · {names.get(method_used, method_used)} · Mốc quan sát {meta['observed_through']}. "
               "Các số nhập dưới đây là giả định. Nhu cầu tuần được phân bổ đều theo ngày.")
    with st.form("purchase_scenario"):
        stock, incoming, time = st.columns(3)
        on_hand = stock.number_input(f"Tồn khả dụng ({key[1]})", min_value=0.0, value=None)
        inbound = incoming.number_input(f"Hàng sẽ về trong kỳ ({key[1]})", min_value=0.0, value=None)
        lead_days = time.number_input("Thời gian giao hàng (ngày)", min_value=1, value=14)
        calculate = st.form_submit_button("Tính kịch bản")
    if calculate and (on_hand is None or inbound is None):
        st.info("Nhập tồn khả dụng và lượng hàng sẽ về trong kỳ. Nhập 0 nếu không có.")
    elif calculate:
        scenario = purchase_scenario(future, date.fromisoformat(meta["observed_through"]),
                                     lead_days, on_hand, inbound)
        shortfall = scenario["net_shortfall"]
        if shortfall is None:
            st.warning(f"Dự báo chỉ bao phủ {scenario['covered_days']}/{lead_days} ngày giao hàng.")
        else:
            expected, gap = st.columns(2)
            expected.metric("Nhu cầu ước tính", f"{scenario['estimated_demand']:,.2f} {key[1]}")
            gap.metric("Lượng thiếu cần rà soát", f"{shortfall:,.2f} {key[1]}")

with experiment:
    etl_path = OUTPUT / "benchmark_etl.csv"
    if etl_path.is_file():
        st.subheader("ETL nhiều tệp CSV và Parquet")
        etl = read("benchmark_etl.csv")
        size = st.selectbox("Quy mô benchmark ETL", sorted(etl["rows"].unique()))
        selected_etl = etl.loc[etl["rows"].eq(size)].copy()
        selected_etl["case"] = selected_etl["engine"] + " · " + selected_etl["format"].str.upper()
        st.bar_chart(selected_etl, x="case", y="total_seconds", x_label="Cấu hình", y_label="Trung vị (giây)")
        st.dataframe(selected_etl.drop(columns="case"), hide_index=True)
        st.caption("Đo đọc tệp, chuẩn hóa, nối ba bảng và tổng hợp theo tuần. Dữ liệu phát sinh, "
                   "mỗi cấu hình có lượt làm nóng và đối chiếu kết quả. Bộ đệm hệ điều hành có thể còn dữ liệu.")
    st.subheader("Spark SQL và Pandas")
    if (OUTPUT / "benchmark.csv").is_file():
        st.image(str(OUTPUT / "benchmark.png"), width=760)
        st.dataframe(read("benchmark.csv"), hide_index=True)
        st.caption("Thời gian xử lý gom nhóm và thu kết quả, tính trung vị sau chạy làm nóng. "
                   "Đầu vào là dữ liệu phát sinh và đã nạp trong bộ nhớ.")
    else:
        st.info("Lần chạy này chưa có phép đo hiệu năng.")
    st.download_button("Tải báo cáo Markdown", (OUTPUT / "report.md").read_bytes(),
                       file_name="bao_cao_thuc_nghiem.md", mime="text/markdown")
