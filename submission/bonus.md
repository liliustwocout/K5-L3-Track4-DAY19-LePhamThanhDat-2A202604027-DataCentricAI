# Báo cáo Bonus — Lab Day 19 (Data-Centric AI & Data Pipelines)

## Phần 1 — ⭐ So sánh C (`v1 + đêm giả`) với A và B trên lát tối

Ở Phần 4 và ô nâng cao, mô hình **C** được huấn luyện trên `D19-v1` (572 khung sạch) cộng thêm **27 khung ban ngày** biến đổi qua `lam_toi(gamma=2.2, he_so=0.45, nhieu=6.0)` (nguồn `aug`, không tốn suất gán nhãn), đối chiếu công bằng cùng mô hình `yolo26n.pt`, 15 epoch, `imgsz=640`, `batch=8`, `seed=0` trên cùng tập test niêm phong (`234` khung / `24` phiên, trong đó lát tối có `42` khung, `847` người, `10` phiên có người).

| Mô hình | Dữ liệu train | `mAP50_tat_ca` | `mAP50_toi` | `recall_toi` | `recall_nguoi_toi` |
|---|---|---:|---:|---:|---:|
| **A · D19-v1** | 572 khung sạch (`v1`) | 0.294 | 0.291 | 0.343 | 0.294 |
| **B · D19-v2** | `v1` + 27 khung thật từ pool (chính sách K) | **0.301** | **0.302** | 0.354 | 0.309 |
| **C · v1 + đêm giả** | `v1` + 27 khung ngày `lam_toi` (`aug`) | **0.301** | 0.294 | **0.359** | **0.323** |

### Đêm giả thay được gì và không thay được gì cho đêm thật?

1. **Những gì đêm giả giúp cải thiện:** So với A, bổ sung 27 khung `lam_toi` giúp C tăng `recall_nguoi_toi` thêm `+0.029` (`0.294 → 0.323`) và nâng `mAP50_tat_ca` lên `0.301` (+0.007) mà không tốn thêm suất gán nhãn. Việc hạ kênh V toàn cục giúp bộ lọc đặc trưng quen hơn với hình dáng người trong vùng tương phản thấp.
2. **Vì sao đêm giả không thể thay thế hoàn toàn đêm thật:** Trên `mAP50_toi` (đo cả độ chính xác/false positive theo mọi ngưỡng tin cậy), C (`0.294`) vẫn thua B (`0.302`) dùng 27 khung quay thật từ pool (`0.294` chỉ nhỉnh hơn A `0.003`). Nguyên nhân vật lý:
   - `lam_toi` chỉ áp dụng suy giảm gamma đồng nhất trên nền ảnh ban ngày còn giữ nguyên bóng đổ sắc nét, không có nguồn sáng cục bộ (đèn đường, đèn pha ô tô/xe máy gây lóa và tương phản cực đoan).
   - Ảnh đêm thật có nhiễu cảm biến phụ thuộc độ phơi sáng/ISO, cân bằng trắng hỗn hợp từ nhiều loại đèn và nhòe chuyển động (motion blur) khi tốc độ màn trập chậm.
   - Do đó, tăng cường bằng đêm giả là biện pháp bổ trợ tiết kiệm ngân sách gán nhãn, nhưng vẫn cần dữ liệu quay đêm thật (đặc biệt qua cổng nguồn `cong_nguon` giữ `val`/`test` hoàn toàn là `goc`) để cải thiện chất lượng phát hiện tổng thể (`mAP50_toi`).

---

## Phần 2 — Bài tập về nhà (Lựa chọn 2): Hàng chờ không phụ thuộc hộp dự đoán (`do_sang`)

### 1. Thiết lập thí nghiệm

Trong pipeline chuẩn, tín hiệu bất định `bat_dinh = 1 - |2·conf - 1|` chỉ tính được khi mô hình `M0` đề xuất được ít nhất một hộp `nguoi` có `conf >= 0.25`. Khi M0 bỏ sót hoàn toàn người trong khung tối, `bat_dinh = None` — khiến chính sách **H** bỏ qua toàn bộ nhóm khung này (trong pool gồm 269 khung / 24 phiên, có tới **50/96** khung thuộc phiên tối và **39/173** khung thuộc phiên sáng bị gán `bat_dinh = None`).

Ta thay `bat_dinh` bằng một tín hiệu hoàn toàn **độc lập với dự đoán của mô hình**: độ sáng trung bình kênh V (`do_sang(anh)` trên ảnh 160×90), ưu tiên các khung tối nhất (`do_sang` tăng dần) ở cùng ngân sách `k = 27` và trần `tran_moi_phien = 4`:
- **Chính sách D (kết hợp `do_sang`):** rút 30% (`round(27 * 0.3) = 8` khung) ngẫu nhiên từ toàn pool, 70% còn lại lấy theo `do_sang` thấp nhất, áp trần 4 khung/phiên (`seed=0`).
- **Chính sách D_pure (thuần `do_sang`):** 100% lấy theo `do_sang` thấp nhất, vẫn giữ trần 4 khung/phiên.

### 2. Bảng so sánh ở cùng ngân sách `k = 27` (269 khung / 24 phiên trong pool, có 9 phiên tối)

| Chính sách | Số khung | Số phiên phủ | Khung thuộc phiên tối | Số phiên tối phủ (trên 9) | Khung `bat_dinh=None` (M0 không đề xuất người) | Max khung / 1 phiên | Độ sáng TB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **H (chỉ `bat_dinh`)** | 27 | 9 | 8 | 3 | 0 | 6 | 98.00 |
| **K (`bat_dinh` + 30% ngẫu nhiên, trần 4)** | 27 | **12** | 8 | 4 | 1 (`U0203`: có 2 người thật) | **4** | 100.38 |
| **D (`do_sang` thấp nhất + 30% ngẫu nhiên, trần 4)** | 27 | **12** | 21 | 7 | 14 | **4** | 41.97 |
| **D_pure (chỉ `do_sang` thấp nhất, trần 4)** | 27 | 8 | **27** | **8** | **18** | **4** | 24.75 |

### 3. Phân tích đánh đổi

- **Độ phủ phiên tối và điểm mù của M0:** Chính sách **D** phủ được **7/9 phiên tối** (`21/27` khung thuộc phiên tối) so với **4/9 phiên tối** (`8/27` khung) của **K** và **3/9 phiên tối** (`8/27` khung) của **H**. Đồng thời **D** bắt được **14 khung** mà M0 hoàn toàn không đề xuất người (`bat_dinh = None`), khắc phục điểm mù cố hữu của active learning dựa trên độ bất định hộp dự đoán.
- **Nhược điểm của tín hiệu thuần độ sáng (`D_pure`):** Vì không nhìn mật độ vật thể hay đa dạng bối cảnh, `D_pure` dồn toàn bộ 27 suất vào 8 phiên tối có độ sáng thấp nhất (`do_sang` trung bình 24.75) và bỏ qua hoàn toàn các phiên sáng hoặc chạng vạng (nơi K cũng tìm thấy 39 khung `bat_dinh = None`). Nếu những khung tối nhất này lại vắng người (cảnh đường trống ban đêm), suất gán nhãn bị lãng phí mà không bổ sung ví dụ người mới.
- **Kết luận thiết kế hàng chờ:** Kết hợp mẫu nền ngẫu nhiên + trần mỗi phiên (`phan_ngau_nhien=0.3`, `tran_moi_phien=4`) giúp **D** vẫn giữ độ phủ tổng thể `12` phiên như **K** nhưng tăng gần gấp đôi số phiên tối (`7` so với `4`). Trong thực tế vận hành, tín hiệu độ sáng/siêu dữ liệu lịch quay nên được dùng để **lọc hoặc cấp quota tối thiểu theo lát cắt yếu** (ví dụ dành riêng một phần ngân sách cho `do_sang < 70`), rồi mới xếp hạng theo bất định hoặc đa dạng cảnh bên trong lát cắt đó.
