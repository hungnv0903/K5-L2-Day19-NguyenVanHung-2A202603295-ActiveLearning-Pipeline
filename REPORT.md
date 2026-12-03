# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cấu hình cố định giữa các vòng: 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh test (gồm 3 đoạn ghi `R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), tổng cộng 96 box: `car`: 82, `truck`: 6, `pedestrian`: 8.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python3 tools/al.py init --seed 42` để chọn 20 ảnh từ tập `pool` trải đều qua cả 7 đoạn ghi (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đồng thời đảm bảo hai ảnh trong cùng đoạn ghi cách nhau ít nhất 3 giây để đa dạng bối cảnh, góc nhìn và điều kiện ánh sáng ngay từ mô hình ban đầu.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ nhất quán theo [docs/GUIDELINE.md](docs/GUIDELINE.md) cho cả bộ test và 3 vòng train, không bổ sung quy ước ngoài bảng. Với các trường hợp ranh giới như xe bán tải (pickup) có khung giá nóc cao ở thùng sau (ví dụ `d19_037.jpg` trong bộ test) hay các xe ở xa sát ngưỡng 16 px (`d19_035.jpg`), tôi giữ đúng nguyên tắc: pickup thùng chuẩn kèm giá nóc vẫn gán `car` (không gán rơ-moóc), chỉ giữ box có chiều cao $\ge 16\text{ px}$ và bỏ phần bị che khuất hoặc quá mờ.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.696 | 0.786 | 0.802 | 0.794 | 0.860 | 0.425 | 0.802 |
| round0 | 20 | 0.871 | 0.878 | 0.823 | 0.849 | 0.925 | 0.867 | 0.821 |
| round1 | 35 | 0.867 | 0.894 | 0.875 | 0.884 | 0.935 | 0.906 | 0.760 |
| round2 | 50 | 0.866 | 0.866 | 0.875 | 0.870 | 0.916 | 0.871 | 0.812 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng IoU 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 60 / 2 / 2 / 11 / 6 | `d19_097.jpg` (độ bất định `0.9091`, `results/round0/scores.csv`): ảnh giao lộ nắng xế có bóng đổ dài, nhiều xe xếp hàng chồng nhau bên trái (trong đó có xe pickup trắng, xe bị cắt ở mép phải và một xe nhỏ phía xa bị gán dư) nên model phân vân cả ranh giới lớp lẫn vị trí box nhỏ sát ngưỡng. |
| round2 | 15 / 15 | 41 / 0 / 0 / 4 / 0 | `d19_207.jpg` (độ bất định `0.9031`, `results/round1/scores.csv`): có xe bị cắt sát mép trái chỉ lộ phần đầu/bánh xe, xe ở xa giữa làn và dãy xe đỗ bên phải bị thân cột đèn và tán cây che một phần (pre-label bỏ sót 1 xe bên phải). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với `baseline` COCO chưa fine-tune (`mAP50 = 0.696`, `Precision = 0.786`, `Recall = 0.802`, `F1 = 0.794`), ngay sau `round0` (20 ảnh) `mAP50` đã tăng mạnh lên `0.871` (`+0.175`). Đến `round2` (50 ảnh), `mAP50` đạt `0.866` (`+0.170` so với baseline), `Precision` đạt `0.866` (`+0.080`), `Recall` đạt `0.875` (`+0.073`) và `F1` đạt `0.870` (`+0.076`). Tuy `mAP50` của `round1` (`0.867`) và `round2` (`0.866`) chững nhẹ so với `round0` (`0.871`), nhưng `Recall` và `F1` đều tăng rõ từ `round0` (`0.823` / `0.849`) lên `round1–round2` (`0.875` / `0.884`–`0.870`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **`truck` cải thiện nhiều nhất:** AP50 tăng từ `0.425` (baseline) lên `0.867` (`round0`), đạt đỉnh `0.906` (`round1`) và ở `round2` đạt `0.871` với `Recall = 1.000` (`TP = 6`, `FN = 0`). Lý do là mô hình COCO gốc thường nhận nhầm rơ-moóc, xe pickup hoặc dự đoán trùng lên thùng/cabin xe tải, còn sau khi fine-tune trên nhãn tự gán, mô hình học được đúng ranh giới quy ước của bài lab (`truck` chỉ ôm xe chở hàng/đầu kéo, bỏ rơ-moóc). Tuy nhiên `Precision` của `truck` ở `round2` vẫn thấp (`0.545`, `FP = 5`) do vẫn còn nhầm một số xe van/pickup lớn sang `truck`.
  - **`car` tăng ổn định:** AP50 từ `0.860` (baseline) lên `0.925` (`round0`), đỉnh `0.935` (`round1`) và `0.916` (`round2`), hưởng lợi từ số lượng mẫu áp đảo trong tập train (33 + 64 + 40 = 137 box qua 3 vòng).
  - **`pedestrian` cải thiện ít nhất và dao động mạnh:** AP50 từ `0.802` (baseline) lên `0.821` (`round0`), giảm xuống `0.760` (`round1`) rồi hồi lại `0.812` (`round2`). Nguyên nhân chính là dữ liệu `pedestrian` rất thưa: cả 3 vòng train chỉ có tổng cộng 9 box `pedestrian` (3 box mỗi vòng), trong khi bộ test chỉ có 8 GT `pedestrian`, nên mô hình chưa học thêm được nhiều dáng người ở xa/mảnh (`FN = 3`, `FP = 0`, `Recall = 0.625` ở `round2`).
- **Lỗi theo ID ảnh (xem `results/round2/test_predictions.csv` và `results/round2/preview.jpg`):**
  - **Ví dụ bỏ sót (`FN = 12` ở `round2`: `car` 9, `pedestrian` 3, `truck` 0):**
    - `d19_035.jpg` (bỏ sót `car` tại `[185.0, 149.0, 205.0, 165.0]`): xe nằm rất xa ở giao lộ dưới bóng râm cây tối màu và có kích thước đúng ngưỡng tối thiểu (`20 × 16 px`), độ tương phản thấp nên không có dự đoán nào vượt ngưỡng tin cậy `0.25`.
    - `d19_037.jpg` (bỏ sót `car` tại `[157.0, 124.0, 404.0, 210.0]`): xe bán tải trắng có khung giá nóc đen ở thùng sau đúng quy ước phải gán `car`, nhưng mô hình không gắn nhãn `car` cho xe này mà lại gán nhầm thành `truck` (`conf = 0.4711`).
  - **Ví dụ nhận nhầm (`FP = 13` ở `round2`: `car` 8, `truck` 5, `pedestrian` 0):**
    - `d19_037.jpg` (nhận nhầm `truck` với `conf = 0.4711` tại `[164.9, 126.3, 402.5, 211.3]`): giả thuyết là phần khung giá chở đồ cao trên thùng bán tải khiến hình dáng xe giống xe tải chuyên dụng trong điều kiện thiếu nhiều mẫu biên `pickup + rack` ở tập train.
    - `d19_024.jpg` (nhận nhầm chồng lấn tại đầu xe tải trắng: `car` `conf = 0.5683` ở `[114.8, 146.6, 144.9, 168.6]` và `truck` `conf = 0.5567` ở `[116.3, 136.3, 147.9, 170.9]`): mặc dù mô hình đã dự đoán đúng toàn bộ xe tải thùng trắng (`truck` `conf = 0.8234` khớp GT `[113, 122, 166, 169]`), đầu cabin tách màu của xe tải vẫn kích hoạt thêm hai box phụ không bị NMS loại bỏ hoàn toàn.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ảnh vòng 0 được lấy ngẫu nhiên đều theo các đoạn ghi nên nhiều khung hình thông thoáng, xe rõ và ít ca nhập nhằng (trung bình chỉ có `42 / 20 = 2.1` box/ảnh).
  - Ngược lại, ảnh vòng 1 và vòng 2 do active learning chọn tập trung mạnh vào các giao lộ đông xe, xe nhỏ ở xa, xe bị cắt ở mép hoặc bị cột đèn/xe khác che khuất (`75 / 15 = 5.0` box/ảnh ở vòng 1 và `45 / 15 = 3.0` box/ảnh ở vòng 2). Nhờ học từ những ca khó ở vòng 1, chất lượng pre-label ở vòng 2 tăng rõ rệt: số thao tác chỉnh sửa giảm từ **21 chỉnh sửa** ở vòng 1 (2 chỉnh tọa độ, 2 đổi lớp, 11 thêm, 6 xóa) xuống chỉ còn **4 box thêm mới** và **0 chỉnh/đổi/xóa** ở vòng 2.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Kích thước test nhỏ (30 ảnh, chỉ từ `R04`, `R05`, `R06`), đặc biệt lớp `truck` chỉ có **6 GT** và `pedestrian` chỉ có **8 GT**. Chỉ cần thay đổi 1–2 dự đoán (như 1 trường hợp nhầm `car`/`truck` hoặc 1 người đi bộ nhỏ bị sót) là `AP50` của lớp đó biến động hàng chục phần trăm và kéo theo `mAP50` chung dao động nhẹ (`0.871 → 0.867 → 0.866`) dù `Recall` tăng từ `0.823` lên `0.875`.
  - Ngoài ra, chỉ đánh giá trên 3 đoạn ghi cố định nên khó phản ánh khả năng tổng quát hóa sang thời tiết, ánh sáng ban đêm hoặc mật độ người đi bộ cao hơn; cũng không có tập validation tách riêng để theo dõi overfitting khi train 50 epoch trên tập nhỏ 20–50 ảnh.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **`round2`** (50 ảnh train) vì đã hoàn thành đủ các vòng bắt buộc theo rubric, `mAP50` trên bộ test đã tiệm cận mức bão hòa quanh `0.866–0.871`, và pre-label ở vòng 2 đã rất ổn định (giữ nguyên 41/45 box).
  - Nếu có thêm hai giờ, tôi sẽ: (1) chạy thêm `round3` nhưng kiểm tra kỹ xem model có chọn được thêm ảnh chứa `pedestrian` và xe bán tải/van dễ nhầm lớp hay không; (2) mở rộng số lượng ảnh test từ nhiều đoạn ghi khác nhau để giảm nhiễu thống kê ở lớp `truck` và `pedestrian`; (3) phân tích sâu thêm các ca `FN`/`FP` dưới ngưỡng tin cậy `0.25` và thử điều chỉnh cấu hình huấn luyện (trên thí nghiệm tách riêng, không dùng điểm test để chọn hyperparameter).
