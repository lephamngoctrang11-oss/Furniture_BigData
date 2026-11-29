from __future__ import annotations

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def table(frame):
    columns = list(frame.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        cells = [f"{x:.4f}" if isinstance(x, float) else str(x) for x in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_forecast_figure(output):
    def series_table(name):
        path = output / f"{name}.parquet"
        if path.is_file():
            return pd.read_parquet(path).assign(week=lambda frame: pd.to_datetime(frame["week"]))
        return pd.read_csv(output / f"{name}.csv", parse_dates=["week"], dtype={"material_id": str})

    history = series_table("weekly_demand")
    forecast = series_table("forecast")
    example = forecast.sort_values(["material_id", "unit"]).iloc[0]
    material, unit = example["material_id"], example["unit"]
    history = history.loc[history["material_id"].eq(material) & history["unit"].eq(unit)]
    forecast = forecast.loc[forecast["material_id"].eq(material) & forecast["unit"].eq(unit)]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.plot(history["week"], history["quantity"], marker="o", label="Lịch sử")
    ax.plot(forecast["week"], forecast["prediction"], marker="o", linestyle="--", label="Dự báo")
    ax.set(title=str(material), xlabel="Tuần bắt đầu", ylabel=f"Lượng ({unit})")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.savefig(output / "forecast_example.png", dpi=150)
    plt.close(fig)
    return material, unit


def write_report(output, context, etl_path=None):
    source = {
        "issues": "Lượng xuất kho theo ngày giao dịch.",
        "synthetic_issues": "Lượng xuất kho mô phỏng từ BOM theo ngày giao dịch mô phỏng.",
        "bom": "Tổng định mức BOM theo ngày đưa dữ liệu vào, đại diện nhu cầu kế hoạch ghi nhận.",
    }[context["source"]]
    simulated = context.get("synthetic_issue_counts", {}).get("synthetic_catalog", 0)
    if simulated:
        source = (
            f"Lượng xuất kho mô phỏng cho toàn danh mục. Có {simulated:,} dòng sinh từ "
            "dạng biến động theo tuần của bộ mô phỏng BOM, với mức lượng và nhiễu giả định. "
            "Lịch sử mô phỏng BOM được giữ lại cho các mã và đơn vị đã khớp."
        )
    plan_section = """## Kế hoạch sản xuất và đối chiếu PSX

Danh mục hạng mục PSX là nguồn chính cho số lượng đặt và thông tin hạng mục.
Bảng đối chiếu cho biết mã PSX nào trong BOM có thể liên kết duy nhất với danh mục.
Để lập nhu cầu theo tuần từ PSX, cần xác nhận khóa ghép ở cấp hạng mục, ngày dự kiến
sản xuất và trạng thái thực hiện. Bảng số lượng theo tuần sẽ có ý nghĩa sau khi
những thông tin này được xác nhận từ hồ sơ sản xuất.
"""
    if "psx_schedule" in context:
        plan = context["psx_schedule"]
        plan_section += (
            f"\nLịch PSX được cung cấp có {plan['lines']} dòng, "
            f"{plan['statuses'].get('matched', 0)} dòng khớp hợp lệ. "
            f"Số nhóm nhu cầu định mức theo tuần là {plan['plan_rows']}. "
            "Dự báo lượng xuất và nhu cầu theo PSX có thể trùng phạm vi. "
            "Hai nguồn được dùng để đối chiếu theo mã, đơn vị và tuần.\n"
        )
    if "orders" in context:
        orders = context["orders"]
        origin = " mô phỏng" if orders["synthetic"] else ""
        plan_section = f"""## Nhu cầu theo đơn hàng

Có {orders['lines']} dòng thuộc {orders['orders']} đơn{origin}. Khóa ghép BOM gồm mã đơn,
mã PSX và tên sản phẩm. Có {orders['matches'].get('matched', 0)} dòng ghép được,
{orders['matches'].get('ambiguous', 0)} dòng ghép mơ hồ và
{orders['matches'].get('unmatched', 0)} dòng không có BOM phù hợp.
Số lượng đặt nhân định mức một sản phẩm, gom theo tuần dự kiến sản xuất,
tạo {orders['plan_rows']} dòng kế hoạch cho đơn đã duyệt, chờ vật tư hoặc đang sản xuất.
Đây là nhu cầu định mức tổng của đơn đang mở, chưa trừ lượng đã xuất hay tồn kho.
Kế hoạch đơn hàng và dự báo chuỗi thời gian là hai nguồn tham chiếu có thể trùng nhu cầu.
"""
    scores = pd.read_csv(output / "holdout_metrics.csv")
    winner_counts = scores.loc[scores["model"].ne("Selected")].sort_values(
        ["MAE", "model"]
    ).drop_duplicates("unit")["model"].value_counts()
    best_units = ", ".join(f"{name} {count}" for name, count in winner_counts.items())
    frequency_path = output / "frequency_metrics.csv"
    frequency = ""
    if frequency_path.is_file():
        segment_scores = pd.read_csv(frequency_path)
        patterns = context["holdout_demand_patterns"]
        segment_view = segment_scores.loc[segment_scores["demand_pattern"].eq("intermittent")]
        frequency = f"""## Kiểm tra theo tần suất phát sinh

Phân loại tại thời điểm chốt tập huấn luyện để kiểm tra. Xuất đều nghĩa là có xuất trong
ít nhất 75% số tuần đã quan sát. Có {patterns.get('regular', 0)} chuỗi xuất đều và
{patterns.get('intermittent', 0)} chuỗi ngắt quãng có dự báo để đánh giá.
Sai số từng đơn vị và phân nhóm có trong `frequency_metrics.csv`.
"""
        if segment_view.empty:
            frequency += "\nBộ dữ liệu lần này không có đủ chuỗi ngắt quãng để đo riêng hiệu quả dự báo của nhóm đó.\n"
        else:
            frequency += f"\n{table(segment_view)}\n"
            if patterns.get("intermittent", 0) < 5:
                frequency += "\nSố chuỗi ngắt quãng còn ít, điểm số phân nhóm chỉ có tính mô tả.\n"
    example_material, example_unit = write_forecast_figure(output)
    selected = pd.DataFrame(context["methods_by_unit"].items(), columns=["Đơn vị", "Mô hình đã chọn"])
    benchmark_path = output / "benchmark.csv"
    performance = "Lần chạy này bỏ qua thực nghiệm hiệu năng."
    if benchmark_path.is_file():
        timings = pd.read_csv(benchmark_path)
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for name, column in (("Spark SQL", "spark_seconds"), ("Pandas", "pandas_seconds")):
            ax.plot(timings["rows"], timings[column], marker="o", label=name)
        ax.set(xscale="log", yscale="log", xlabel="Số dòng", ylabel="Trung vị thời gian (giây)")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(output / "benchmark.png", dpi=150)
        plt.close(fig)
        view = timings[["rows", "groups", "repeats", "spark_seconds", "pandas_seconds"]]
        count = int((view["spark_seconds"] < view["pandas_seconds"]).sum())
        cases = len(view)
        performance = f"""Spark SQL và Pandas cùng tổng hợp lượng theo vật tư và tuần trên dữ liệu
phát sinh xác định. Kết quả từng nhóm đã được đối chiếu. Mỗi bên chạy làm nóng một lần,
sau đó đo các lần lặp và lấy trung vị. Phép đo bao gồm gom nhóm và nhận kết quả phía Python,
với đầu vào đã nạp trong bộ nhớ và phiên Spark đã khởi động.

{table(view)}

![Thời gian gom nhóm](benchmark.png)

Spark có trung vị thấp hơn ở {count}/{cases} quy mô thử nghiệm. Kết quả áp dụng cho
phép gom nhóm trên cấu hình đã đo. Đánh giá cụm nhiều máy và đọc dữ liệu từ ổ đĩa nằm ngoài phép đo này.
"""
    gap = (
        "Tuần cuối chưa đầy đủ được loại khỏi huấn luyện. Kết quả cho tuần này là ước tính cả tuần "
        "và được dùng làm bước đệm trước các tuần tương lai." if context["partial_week_excluded"]
        else "Khoảng quan sát kết thúc đúng Chủ nhật."
    )
    psx_audit = context.get("psx_audit")
    audit = ""
    if psx_audit:
        total = psx_audit["total"]
        before = psx_audit["raw_unique"]
        after = psx_audit["normalized_unique"]
        audit = f"""
Khớp duy nhất trước chuẩn hóa {before}/{total} ({before / max(total, 1):.1%}),
sau chuẩn hóa {after}/{total} ({after / max(total, 1):.1%}). Chuẩn hóa chữ hoa,
khoảng trắng Unicode và các dạng dấu gạch nối. Mã thiếu, mã không có ứng viên
chính xác và mã có nhiều hạng mục được ghi lý do riêng trong `psx_links.csv`.
"""
    etl = ""
    etl_path = etl_path or output / "benchmark_etl.csv"
    if etl_path.is_file():
        etl_data = pd.read_csv(etl_path)
        etl_view = etl_data[["rows", "engine", "format", "input_files", "input_bytes",
                             "read_seconds", "clean_seconds", "join_seconds", "weekly_seconds", "total_seconds"]]
        largest = etl_data.loc[etl_data["rows"].eq(etl_data["rows"].max())]
        fastest = largest.loc[largest["total_seconds"].idxmin()]
        size_report = (
            f"Ở quy mô lớn nhất ({int(fastest['rows']):,} dòng), cấu hình có trung vị thấp nhất là "
            f"{fastest['engine']} đọc {fastest['format'].upper()}, {fastest['total_seconds']:.3f} giây."
        )
        etl = f"""## Benchmark ETL nhiều tệp

Đầu vào phát sinh có cùng nội dung ở CSV và Parquet. ETL đọc từ hệ thống tệp, ép kiểu, lọc
dòng lỗi, nối danh mục 800 mã, bảng PSX 100.000 mã và bảng BOM 200.000 dòng, rồi gom theo tuần.
Pandas xử lý theo từng tệp và cộng các tổng nhóm. Spark phân phối task cục bộ và materialize
từng chặng để đo. Số dòng hợp lệ, số dòng sau nối và tổng từng nhóm được đối chiếu.

{table(etl_view)}

{size_report}

Số liệu là trung vị sau một lượt làm nóng, trong phiên đã chạy. Hệ điều hành có thể giữ dữ liệu
trong bộ đệm. Chi phí sinh dữ liệu và khởi tạo phiên nằm ngoài phép đo. Trung vị tổng được đo
độc lập, vì vậy có thể khác tổng trung vị từng chặng. Thời gian nối gồm đọc bảng chiều ở Spark.

`local[2]` dùng hai luồng thực thi task, còn `local[*]` dùng số luồng Spark nhận được trên
cùng máy. Nhiều luồng có thể giảm thời gian xử lý hoặc làm tăng cạnh tranh CPU, bộ nhớ và I/O.
Khi bảng vừa RAM, Pandas có thể lợi thế vì không qua lập lịch task và shuffle. Spark hỗ trợ
chia việc theo phân vùng, spill và mở rộng nhiều máy cho tải lớn hơn. Hiệu năng cụm nhiều máy
cần được xác nhận bằng một phép đo riêng.
"""
    report = f"""# Báo cáo thực nghiệm dự báo nhu cầu vật tư nội thất

## Bài toán và kiến trúc

Hệ thống hỗ trợ ước lượng lượng vật tư theo từng tuần để tham khảo khi lập kế hoạch
sản xuất. PySpark đọc và kiểm tra CSV, chuẩn hóa khóa và kiểu dữ liệu, đối chiếu BOM
với danh mục và đơn hàng. Spark SQL xây dựng chuỗi theo mã vật tư và đơn vị.
Scikit-learn và XGBoost huấn luyện mô hình theo thời gian. Streamlit đọc kết quả
để người dùng lọc vật tư, xem dự báo, sai số và nhu cầu định mức theo đơn hàng.

## Nguồn và chất lượng dữ liệu

{source} Khoảng ngày có bản ghi từ {context['source_first']} đến {context['source_last']}.
Có {context['catalog_rows']} dòng danh mục vật tư, {context['work_rows']} hạng mục và
{context['events']} dòng nhu cầu hợp lệ. Số mã danh mục xuất hiện trong BOM là
{context['catalog_bom_codes']}. {context['rejected_events']} dòng bị loại và
{context['catalog_matched_events']} dòng khớp danh mục theo mã vật tư và đơn vị.
Đối chiếu BOM với danh mục hạng mục cho {context['psx_link_counts'].get('matched', 0)}
cặp đơn hàng–PSX khớp duy nhất, {context['psx_link_counts'].get('ambiguous', 0)} cặp mơ hồ và
{context['psx_link_counts'].get('unmatched', 0)} cặp không khớp.
{audit}

Spark SQL tổng hợp theo thứ Hai của tuần, mã vật tư và đơn vị. Tuần không có bản ghi
sau khi chuỗi xuất hiện được điền 0 nếu nằm trong khoảng quan sát.
Có {context['weekly_series']} chuỗi trong {context['history_weeks']} tuần đầy đủ.
{gap}
Spark xử lý và tổng hợp dữ liệu. Các bảng phục vụ demo được ghi Parquet nén Snappy
bằng PyArrow sau khi thu kết quả ở driver. Bước huấn luyện đọc bảng tuần từ Parquet.
Dashboard ưu tiên Parquet và cung cấp CSV để tải về hoặc đối chiếu.

## Phương pháp dự báo

Random Forest và XGBoost dùng tối đa 8 độ trễ, trung bình 4 và 8 tuần, độ lệch chuẩn,
min và max theo cửa sổ, nhóm vật tư, tháng, tuần chu kỳ và tỷ lệ tuần có xuất.
Đặc trưng ở mỗi bước chỉ dùng lịch sử đã có. Tỷ lệ phát sinh giữ ở mốc chốt khi dự báo.
Mean4 dùng trung bình 4 tuần gần nhất. Cả ba dự báo đệ quy, dùng kết quả của từng mô hình
làm đầu vào cho bước tiếp theo. Hai mô hình cây dùng cấu hình cố định và seed 42.
Chọn theo MAE riêng cho từng đơn vị trên giai đoạn có tuần bắt đầu từ {context['selection_start']}
đến {context['selection_end']}, sau đó đánh giá trên giai đoạn độc lập từ {context['holdout_start']}
đến {context['holdout_end']}. MAE và RMSE mang cùng đơn vị với lượng vật tư.
MAPE là tỷ lệ sai số trung bình tính theo phần trăm trên các kỳ có lượng thực dương.
Cột `mape_observations` ghi số dự báo dùng để tính MAPE.

{table(selected)}

## Kết quả kiểm tra theo đơn vị

{table(scores)}

Số đơn vị có MAE thấp nhất trên tập kiểm tra theo từng phương pháp là {best_units}.
Selected biểu thị phương pháp đã chọn từ giai đoạn trước. Dự báo và chấm điểm chỉ áp dụng
cho chuỗi có đủ 4 tuần đầu vào. Độ phủ kiểm tra là {context['holdout_scored_rows']}/{context['holdout_rows']}
cặp chuỗi–tuần. Mô hình cuối được huấn luyện lại trên toàn bộ tuần đầy đủ và tạo dự báo
cho {context['forecast_series']} chuỗi trong {context['horizon']} tuần tiếp theo.

Ví dụ lịch sử và dự báo cho vật tư `{example_material}`, đơn vị {example_unit}.
Nếu có tuần cuối đang dở dang, điểm dự báo đầu tiên là ước tính cho cả tuần đó.

![Lịch sử và dự báo theo tuần](forecast_example.png)

{frequency}
{plan_section}
## Hiệu năng xử lý

Môi trường ghi nhận gồm Python {context['python_version']}, Spark {context['spark_version']},
Pandas {context['pandas_version']}, Spark master `{context['spark_master']}`,
{context['logical_cpus']} CPU logic và `{context['os']}`.

{performance}

{etl}

## Giới hạn và hướng đánh giá tiếp

BOM phản ánh kế hoạch được ghi nhận tại thời điểm nhập dữ liệu. Điểm số trên BOM hoặc
dữ liệu mô phỏng phản ánh khả năng dự báo trên nguồn tương ứng. Đánh giá nhu cầu sử dụng
thực tế cần lịch sử xuất kho đã xác nhận. Khoảng quan sát
ngắn hạn chế việc kiểm tra tính mùa vụ. Lượng dự báo là đầu vào tham khảo cho kế hoạch
mua hàng. Để tính lượng mua cần bổ sung tồn khả dụng, hàng đang về và kế hoạch sản xuất.
Dashboard có phép mô phỏng lượng thiếu trong thời gian giao hàng. Người dùng nhập tồn khả dụng
và hàng sẽ về trong kỳ, còn nhu cầu tuần được phân bổ đều theo ngày. Khi dự báo chưa bao phủ
đủ thời gian giao hàng, giao diện báo thiếu độ phủ.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
