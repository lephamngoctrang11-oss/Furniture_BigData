# Dự báo nhu cầu vật tư ngành nội thất

PySpark và Spark SQL xử lý dữ liệu. Random Forest, XGBoost và đường cơ sở trung bình 4 tuần dự báo lượng theo từng mã vật tư và đơn vị. Streamlit trình bày lịch sử, dự báo, chất lượng dữ liệu và kết quả thực nghiệm.

## Chạy trên Windows

Từ thư mục `Furniture_BigData`, dùng Python 3.12 và JDK 17 trở lên. Nếu `python` trỏ vào Microsoft Store, dùng đường dẫn tới Python đã cài để tạo môi trường.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Chạy trên Linux

Từ thư mục repo, với Python 3.12 và JDK 17 trở lên:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --data-dir dulieu --issues dulieu/Lich_Su_Xuat_Kho_Mo_Phong_800.csv
python -m streamlit run app.py -- --demo
```

Dashboard mở tại `http://localhost:8501` theo cấu hình mặc định. Script dùng `JAVA_HOME` khi có JDK hợp lệ và tìm Java trên PATH trong trường hợp còn lại. PySpark cần kết nối TCP nội bộ giữa tiến trình Python và Java.

### Chạy bộ demo chính

Từ thư mục repo, chạy:

```powershell
.\.venv\Scripts\python.exe run.py --data-dir .\dulieu --issues .\dulieu\Lich_Su_Xuat_Kho_Mo_Phong_800.csv
.\.venv\Scripts\python.exe -m streamlit run app.py -- --demo
```

Để tạo lại lịch sử mô phỏng 800 mã, chạy `.\.venv\Scripts\python.exe generate_demo_issues.py`. Script dùng biến động tuần của lịch sử mô phỏng BOM và giả định lượng theo đơn vị, rồi ghi tệp riêng với nhãn `synthetic_catalog` cho giao dịch bổ sung. Sai số trên lượng xuất mô phỏng chỉ mô tả kết quả chạy demo.

Tab **Kế hoạch sản xuất** dùng danh mục hạng mục PSX nguồn và hiển thị kết quả đối chiếu với BOM. Muốn tính nhu cầu theo tuần từ dữ liệu PSX, cần xác nhận khóa ghép đến cấp hạng mục và có ngày sản xuất dự kiến cùng trạng thái. Tệp đơn hàng mô phỏng chỉ dùng khi chạy kịch bản riêng với `--orders`.

Pipeline ưu tiên `Danh_Muc_Vat_Tu_Chuan_800.csv` nếu có, sau đó dùng `Danh_Muc_Vat_Tu.csv`. Dùng `--catalog` để chỉ định tên hoặc đường dẫn khác. Tab **Danh mục vật tư** hiển thị cả các mã chưa có lịch sử và cho biết trạng thái BOM, lịch sử và dự báo.

Trong tab **Lịch sử và dự báo**, chọn **Tự động**, **Random Forest**, **XGBoost** hoặc **Trung bình 4 tuần**. Chế độ tự động chọn theo MAE trên giai đoạn chọn mô hình của từng đơn vị đo. Khi chọn thủ công, biểu đồ, bảng và CSV tải về dùng cùng phương pháp.

### Chạy với bộ dữ liệu nghiệp vụ từ Drive

Dùng `Lam_sach_du_lieu_Drive.py` để tạo thư mục `Du_lieu_sach` cạnh repo. Đầu vào là thư mục Drive đã đồng bộ hoặc tệp ZIP chứa năm tệp `bom_chiet_tinh_2.xlsm`, `bom_chiet_tinh.xlsm`, `kht_tracking.xlsx`, `kht.xlsx` và `theo_doi_vat_tu.xlsx`. Thành viên có quyền truy cập dữ liệu có thể chạy từ PowerShell trong repo:

```powershell
.\.venv\Scripts\python.exe Lam_sach_du_lieu_Drive.py --input "D:\Drive\du-lieu-nghiep-vu" --output ..\Du_lieu_sach
.\.venv\Scripts\python.exe run.py --clean-data ..\Du_lieu_sach
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Nếu đã có bộ CSV sạch, bắt đầu từ lệnh `run.py`. Khi làm sạch lại dữ liệu, chọn thư mục đầu ra mới rồi truyền đường dẫn đó vào pipeline và dashboard.

Spark kiểm tra số dòng theo manifest và xuất 11 bảng Parquet có kiểu dữ liệu vào `outputs/drive`, cùng bảng tồn kho nếu đã nhập báo cáo. Khi bộ CSV được cập nhật, dashboard đọc bản CSV mới và dùng Parquet sau khi chạy lại pipeline. Có thể chọn thư mục CSV khác bằng `python -m streamlit run app.py -- outputs duong-dan-CSV-sach`. Thêm `--demo` sau dấu phân cách của Streamlit để xem bộ kết quả demo cũ đã tạo trước đó.

Dashboard mở trang tổng quan và dùng menu dọc bên trái cho danh mục, PSX, tiến độ, chiết tính, BOM, YCVT/PO, từng lần nhận hàng và kiểm tra dữ liệu. Nhu cầu của cùng một nhóm PSX dùng BOM nếu có bản phù hợp, hoặc chiết tính nếu chưa có BOM. Nhóm đã đóng được loại khỏi kế hoạch. Nhóm có liên kết mơ hồ, nhiều phiên bản hoặc dòng vật tư cần xác nhận xuất hiện trong bảng rà soát. Chênh lệch với lượng hàng đã về dựa trên các nhóm đã đối chiếu. Để tính lượng thiếu thực tế, cần phiếu xuất kho và tồn khả dụng tại ngày chốt.

Trong **Vật tư công trình → Kế hoạch và mua hàng**, chọn công trình, tiến độ PSX, số ĐH và kho. Với nhóm ghi **Chưa có BOM**, hệ thống dùng chiết tính khớp khóa và hợp lệ. Biểu đồ đếm nhóm PSX theo tiến độ và so sánh các lượng của một mã–đơn vị–đơn hàng. Chứng từ mua được ghép theo công trình, số ĐH, mã và đơn vị. SL cần mua chỉ được tính là đã đặt nếu có số PO. Dòng hủy, lệch đơn vị hoặc trùng nội dung vẫn xem được trong chi tiết.

Khi lọc tiến độ, nhu cầu hiển thị theo nhóm PSX đang xem. Lượng mua, nhận hàng và các chênh lệch vẫn thuộc phạm vi phần nhu cầu đang mở tính được của cùng ĐH. **Còn cần về** là nhu cầu đang mở trừ lượng đã về và SDTK có số lượng. **Chưa được PO bù** trừ thêm lượng chưa về theo PO. Cả hai là số tham khảo theo hồ sơ. SDTK dạng chữ được giữ ở chi tiết và chỉ quy đổi khi ghép được số lượng rõ ràng với đúng đơn vị vật tư. Tồn kho báo cáo được hiển thị để đối chiếu. Xem phiếu xuất kho để xác định đã dùng thực tế.

#### Nhập phiếu xuất kho từ ERP và cập nhật dự báo

```powershell
.\.venv\Scripts\python.exe import_issues.py --input "D:\Drive\bảng kê phiếu xuất.xlsx" --clean-data ..\Du_lieu_sach
.\.venv\Scripts\python.exe run.py --clean-data ..\Du_lieu_sach --issue-types PX
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Trình nhập nhận bảng kê có hai dòng tiêu đề Chứng từ / Vật tư / Kho / Công trình. Script bỏ dòng phân cách ngày, giữ loại chứng từ, số phiếu, nguồn và dòng Excel. Dòng giống nhau được gắn cờ để rà soát. Dữ liệu đang nhập có 26.069 dòng gồm `PX`, `DC`, `X1`, `X2`, `HD`, `XT`. Mục **Xuất kho** lọc các loại đó theo thời gian, mã vật tư, đơn vị, kho và công trình. Tổng lượng và biểu đồ lượng xuất chỉ hiện khi chọn một mã–đơn vị.

Spark lưu `xuat_kho.parquet`, tổng hợp lịch sử theo mã–đơn vị–tuần và huấn luyện các phương pháp trên dòng có lượng dương của loại `PX` mặc định. Chỉ mở rộng `--issue-types` sau khi xác định các loại chứng từ cần tính vào nhu cầu. Trong dự báo, kiểm tra ngày chốt lịch sử, xem sai số trên giai đoạn giữ lại và so sánh Trung bình 4 tuần, Random Forest, XGBoost. Số dự báo gộp toàn phạm vi lịch sử, theo mã–đơn vị. Thử kịch bản chờ hàng bằng tồn khả dụng và lượng hàng sẽ về do người dùng xác nhận. Tệp mới cập nhật cần chạy lại ETL để đồng bộ dự báo.

Luồng demo ngắn là **Dashboard → Tra phiếu xuất → chọn mã → Xem dự báo của mã đang chọn**. Random Forest và XGBoost dùng chung đặc trưng với ma trận thưa để giữ được nhiều mã vật tư. Giá trị số bằng 0 được lưu tường minh để XGBoost phân biệt với dữ liệu thiếu. Kết quả thực nghiệm Spark và Pandas xem ở **Thực nghiệm Spark** cùng ứng dụng.

Trong **Vật tư công trình**, mở **Phiếu xuất thực tế cho công trình** để đối chiếu lượng xuất tại kho cho công trình ghép được một cách duy nhất. Bảng kê hiện có mã công trình nhưng thiếu số ĐH và PSX nên báo cáo lượng xuất ở cấp công trình. Nếu đã có CSV chuẩn khác, vẫn có thể truyền `--issues duong-dan-xuat-kho.csv` cùng `--clean-data`. Cột bắt buộc theo `issue_template.csv`. Có thể thêm `project_id`, `warehouse_id` và `psx_id` để truy vết nguồn. Nếu có lịch sử mới hơn, nhập bản cập nhật để kỳ dự báo còn phù hợp với ngày lập kế hoạch.

#### Cập nhật báo cáo tồn kho

Nhập file Excel `.xls` có các cột `Mã số`, `Tên mặt hàng`, `Đvt`, `Tồn kho`, `WarehouseCode` và dòng phụ `Số lượng`. Có thể trỏ `--input` đến file trong thư mục Google Drive đã đồng bộ trên máy rồi chạy lại khi báo cáo thay đổi.

```powershell
.\.venv\Scripts\python.exe import_inventory.py --input "D:\Drive\báo cáo tồn kho.xls" --clean-data ..\Du_lieu_sach
```

Thêm `--stock-date YYYY-MM-DD` khi biết ngày chốt. Script bỏ dòng tổng nhóm, giữ số tồn âm và bằng 0, đồng thời kiểm tra khóa mã vật tư × đơn vị × kho trước khi thay thế `ton_kho.csv`. Mục **Tồn kho** có bộ lọc và CSV tải về. Trong **Vật tư công trình**, chọn một kho để xem các mã đang có nhu cầu cần rà soát theo ưu tiên sản xuất. Danh sách chỉ rõ tồn âm, tồn bằng 0, lệch đơn vị và mã vắng trong báo cáo của kho được chọn. Nếu kho khác có tồn dương cùng mã và đơn vị, bảng hiển thị mã kho để liên hệ kiểm tra. Cần thêm lượng đã xuất và tồn khả dụng phân bổ theo công trình để tính lượng thiếu thực tế. Chạy lại `run.py` nếu cần cập nhật Parquet, kèm `--issues` nếu cần huấn luyện lại.

Pipeline ưu tiên thư mục `dulieu/` trong repo và tìm thư mục cùng tên ở cấp cha khi repo chưa có dữ liệu. Dùng `--data-dir E:\duong-dan\dulieu` để chỉ định bộ dữ liệu khác. Khi chạy với `--issues`, truyền đường dẫn tương ứng tới lịch sử xuất kho. Dùng `--horizon` để đổi số tuần dự báo và `--skip-benchmark` để chỉ cập nhật kết quả pipeline. Nếu dùng `--output`, truyền cùng thư mục cho dashboard qua `streamlit run app.py -- duong-dan-ket-qua`.

## Dữ liệu và phương pháp

Thư mục `dulieu/` trong repo chứa danh mục vật tư, danh mục hạng mục PSX, dữ liệu BOM và ba bảng mô phỏng. Bản BOM đi kèm chỉ giữ các trường pipeline đọc, gồm mã, tên sản phẩm, vật tư, định mức, số lượng, ngày và phiên bản. Hai lịch sử xuất kho và bảng đơn hàng mô phỏng có cột `data_source` để truy vết nguồn.

- BOM hiện cung cấp lượng kế hoạch bằng cột `Tổng định mức` theo `Ngày đưa dữ liệu vào`. Các trường nhận hàng mô tả trạng thái vật tư vào kho. Dự báo lượng xuất kho dùng nguồn riêng qua `--issues`.
- Đối chiếu danh mục theo mã vật tư và đơn vị sau chuẩn hóa chữ hoa và khoảng trắng. Các chênh lệch được giữ lại theo mã và đơn vị nguồn. Tách riêng những đơn vị đo khác nhau. Mã PSX được kiểm tra để phát hiện liên kết thiếu hoặc mơ hồ. Lượng BOM đã là tổng định mức nên giữ nguyên lượng đó khi gom nhóm.
- Lịch tuần bắt đầu thứ Hai. Tuần đầu hoặc cuối quan sát chưa đầy đủ được loại khỏi lịch sử huấn luyện. Tuần cuối dở dang có ước tính riêng trước ba tuần tương lai mặc định. Tuần trống sau khi vật tư xuất hiện được điền 0. Giả định này yêu cầu nguồn bao phủ đầy đủ các giao dịch trong khoảng quan sát.
- Trung bình 4 tuần dùng bốn tuần gần nhất. Random Forest và XGBoost dùng cùng bộ đặc trưng gồm tối đa tám độ trễ, thống kê trượt, nhóm vật tư, tháng, tuần chu kỳ và tỷ lệ tuần phát sinh. Tỷ lệ xuất tính đến mốc dự báo, giữ nguyên qua các bước dự báo đệ quy. Chọn theo MAE cho từng đơn vị trên giai đoạn chọn phương pháp, rồi đánh giá MAE, RMSE và MAPE trên giai đoạn giữ lại theo thứ tự thời gian. MAPE dùng các kỳ có lượng thực dương và xuất số kỳ tính được. Tập kiểm tra đo ba kỳ sau cùng một khoảng chờ như dự báo tương lai.
- Đánh giá theo tần suất ghi chuỗi có tỷ lệ xuất từ 75% là xuất đều và dưới 75% là ngắt quãng. Tỷ lệ phân nhóm chỉ dùng dữ liệu trước kỳ kiểm tra. Tab đánh giá có đồ thị lượng thực và dự báo, cùng CSV các mã mà hai mô hình cây có MAE cao hơn đường cơ sở.
- Spark xử lý và tổng hợp dữ liệu. Pipeline xuất các bảng demo thành Parquet Snappy bằng PyArrow từ kết quả thu ở driver. Cách xuất này dùng chung trên Windows và Linux, kể cả Windows thiếu thư viện ghi tệp Hadoop. Khâu huấn luyện đọc Parquet tuần, dashboard ưu tiên Parquet và vẫn có CSV để tải. Việc huấn luyện và phục vụ demo dùng bảng tổng hợp vừa bộ nhớ.
- Dữ liệu có dưới 13 tuần đầy đủ, hoặc dưới 15 tuần đầy đủ nếu ngày cuối rơi giữa tuần, chưa đủ cho thiết kế tách thời gian này.

### Dùng lịch sử xuất kho

Điền `issue_template.csv` bằng dữ liệu thật với `issue_id` duy nhất, `issue_date` theo YYYY-MM-DD, mã, đơn vị và lượng xuất dương theo cùng một đơn vị chuẩn cho mỗi chuỗi. Tệp dùng UTF-8 và dấu phẩy phân cách. Lượng dùng dấu chấm thập phân. Nếu có biên quan sát được xác nhận, truyền ngày bắt đầu và kết thúc để nhận diện các ngày có đủ dữ liệu nhưng không phát sinh giao dịch.

```powershell
.\.venv\Scripts\python.exe run.py --issues path\issues.csv --observed-from 2026-08-03 --observed-through 2026-11-29
```

### Chạy kịch bản đơn hàng riêng

Truyền `--orders path\orders.csv`. Các cột gồm `order_line_id,order_id,psx_id,item_id,product_name,order_date,planned_production_date,ordered_quantity,status`. Hai ngày dùng YYYY-MM-DD. Dùng một dòng cho mỗi hạng mục trong đơn và tên sản phẩm trùng với BOM. Khóa ghép gồm `order_id`, `psx_id`, `product_name`. Mỗi khóa cần xác định duy nhất một dòng đơn khi có BOM. Các dòng chưa khớp hoặc có khóa mơ hồ hiện trong bảng đối chiếu.

Với trạng thái `confirmed`, `waiting_material` và `in_production`, hệ thống nhân số lượng đặt với định mức một sản phẩm và gom theo tuần sản xuất, mã vật tư, đơn vị và loại cung ứng. Lượng này còn bao gồm phần đã xuất nếu đơn vẫn mở. Không cộng trực tiếp với dự báo chuỗi thời gian vì hai nguồn có thể phản ánh cùng nhu cầu.

### Dùng lịch PSX và liên kết đã xác nhận

Truyền `--psx-schedule path/psx_schedule.csv` với các cột:

```text
psx_id,item_id,bom_order_id,bom_psx_id,bom_product_name,planned_production_date,status
```

Hai cột đầu xác định hạng mục ở danh mục PSX. Bộ ba cột `bom_*` xác định sản phẩm trong BOM theo số đơn, mã PSX và tên sản phẩm. Ngày dùng YYYY-MM-DD. Trạng thái hợp lệ gồm `confirmed`, `waiting_material`, `in_production`, `completed` và `cancelled`. Mỗi liên kết hợp lệ cần là một–một ở cấp hạng mục và sản phẩm BOM. Pipeline lấy số lượng đặt từ PSX, loại khỏi tính toán liên kết mơ hồ và sản phẩm có nhiều phiên bản BOM, rồi tổng hợp dòng đang mở. Lịch và kết quả đối chiếu được xuất riêng. Bản demo hiện tại chưa có lịch và bảng liên kết đã xác nhận.

Tab kế hoạch có kịch bản tham khảo dùng tồn khả dụng, hàng về trong kỳ và thời gian giao hàng do người dùng nhập. Hệ thống chia đều dự báo tuần theo ngày, sau đó ước lượng phần thiếu. Nếu dữ liệu dự báo chưa bao phủ hết thời gian giao hàng, hệ thống báo thiếu độ phủ.

## Benchmark ETL

```powershell
.\.venv\Scripts\python.exe benchmark_etl.py --sizes 1000000 5000000 --files 20 --repeats 2
```

Trên Linux dùng `python benchmark_etl.py` sau khi kích hoạt môi trường. Dùng `--masters 'local[2]' 'local[*]'` để chỉ định số luồng và đặt dấu nháy quanh đối số chứa dấu sao. Phép đo đọc nhiều tệp, làm sạch, nối ba bảng và gom nhóm theo tuần trên cả CSV lẫn Parquet. Kết quả của các cấu hình phải khớp từng nhóm mới được xuất. Dữ liệu phát sinh nằm trong thư mục tạm và được dọn sau khi đo. Chạy phép đo khi máy ít tải.

## Kiểm thử

Từ thư mục repo, sau khi kích hoạt môi trường, chạy `python -m unittest test_project` để kiểm tra đặc trưng, nhóm tần suất và nhu cầu trong thời gian giao hàng. Dùng thêm `python test_spark.py` để kiểm tra môi trường Spark và liên kết lịch PSX trên dữ liệu kiểm thử.

## Kết quả

| Tệp trong `outputs/` | Nội dung |
| --- | --- |
| `materials.csv`, `work_items.csv` | Danh mục đã chuẩn hóa |
| `psx_links.csv` | Đối chiếu cặp đơn hàng–PSX với hạng mục |
| `orders.csv`, `order_material_plan.csv` | Dòng đơn sau đối chiếu BOM và nhu cầu định mức theo tuần, khi truyền `--orders` |
| `demand_events.csv`, `weekly_demand.csv` | Lượng sự kiện hợp lệ và dữ liệu tuần |
| `rejected_events.csv` | Dòng bị loại nếu có |
| `forecast.csv`, `forecast_model.joblib` | Dự báo theo vật tư và mô hình đã huấn luyện |
| `forecast_by_method.csv` | Dự báo riêng của Random Forest, XGBoost và trung bình 4 tuần |
| `validation_metrics.csv` | Kết quả chọn phương pháp |
| `holdout_metrics.csv`, `series_metrics.csv`, `holdout_predictions.csv` | Sai số theo đơn vị, mã vật tư và dự báo kiểm tra |
| `frequency_metrics.csv` | Sai số theo đơn vị và tần suất phát sinh |
| `weekly_demand.parquet`, `demand_events.parquet` | Bảng trung gian Parquet nén Snappy |
| `psx_schedule_audit.csv` | Kết quả kiểm tra liên kết lịch PSX được cung cấp |
| `benchmark.csv`, `benchmark.png` | Thời gian gom nhóm trên dữ liệu phát sinh xác định |
| `benchmark_etl.csv` | Thời gian ETL theo quy mô, định dạng và cấu hình Spark/Pandas |
| `metadata.json`, `report.md` | Thông tin lần chạy và báo cáo thực nghiệm |

Benchmark gom nhóm trong bộ nhớ và benchmark ETL nhiều tệp là hai phép đo riêng. Báo cáo ghi cấu hình Spark, số lần lặp, đối chiếu kết quả và trung vị. Pipeline tạo lại các tệp kết quả trong `outputs/` sau khi clone.
