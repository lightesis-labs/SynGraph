# Đo phần chép qua lại giữa card đồ họa và CPU (2026-12-13)

Máy: i5-13600K, RTX 4070 (driver 610.88), Windows 11, Python 3.14.5, NumPy 2.5.5, `OPENBLAS_NUM_THREADS=6`.
Dữ liệu ngẫu nhiên đã chuẩn hóa, chiều 1024, hạt giống 7, lấy trung vị 7 lần (số liệu đầy đủ: `results/transfer.json`).
Lệnh: `OPENBLAS_NUM_THREADS=6 SYNBIT_PATH=H:/SynBit python bench/transfer_bench.py`
Mã đo: `bench/transfer_bench.py` (lặp lại đúng các bước của `GpuCompute.scores`).

| Bản ghi | Số câu hỏi | Đưa lên (ms) | Tính trên card (ms) | Kéo về (ms) | CPU lọc + top-K (ms) | Cả đường card (ms) | Bản CPU (ms) |
|---|---|---|---|---|---|---|---|
| 20k | 1 | 0.01 | 0.80 | 0.03 | 0.03 | 0.72 | 3.9 |
| 20k | 32 | 0.03 | 2.7 | 1.0 | 4.4 | 4.1 | 11.2 |
| 20k | 256 | 0.2 | 20.8 | 9.3 | 36.0 | 28.6 | 31.8 |
| 100k | 1 | 0.01 | 1.45 | 0.08 | 0.21 | 1.56 | 19.4 |
| 100k | 32 | 0.04 | 5.5 | 4.8 | 22.4 | 11.7 | 50.3 |
| 100k | 256 | 0.15 | 42.1 | 48.0 | 202.7 | 150.7 | 191.5 |

"Cả đường card" là phần `scores()` (đưa lên + tính + kéo về), chưa gồm bước lọc + top-K của CPU.
Điểm trên ngưỡng khớp bản CPU tuyệt đối (sai lệch 0.0) ở mọi dòng.

## Kết luận
- Một câu hỏi lẻ (trường hợp server): chép qua lại gần như không đáng kể (≤ 6% thời gian), card nhanh hơn CPU 5–12 lần. Không cần sửa.
- Lô lớn (256 câu): ma trận điểm kéo về là 20–100 MB; ở 100k bản ghi thời gian kéo về (48 ms) hơn cả thời gian tính (42 ms), và bước CPU lọc + chọn top-K (203 ms) còn lớn hơn cả hai. Thắt cổ chai khi dựng bảng cạnh hàng loạt là **bước chọn trên CPU**, không phải đường truyền.
- Đẩy lọc ngưỡng + top-K lên card (chỉ kéo về K ứng viên mỗi hàng) sẽ giúp đáng kể khi dựng bảng/nạp lô, và hầu như không giúp truy vấn lẻ.
- (Phần 2 bên dưới đã làm bước lọc trên card.) Hạn chế: chỉ một máy; nhân tính có thể chạy bất đồng bộ nên số "đưa lên" rất nhỏ chỉ là thời gian xếp hàng — số tổng thể ("cả đường card") đáng tin hơn.

---

# Phần 2: lọc ngưỡng ngay trên card (đã làm, 2026-12-13)

Sau phần 1 đã thêm `hits()`: card tự lọc các mục đạt ngưỡng, chỉ kéo về các mục đó (không kéo cả ma trận điểm).
Lưu ý: `results/transfer.json` hiện là lần chạy phần 2 (dữ liệu có cụm: mỗi câu hỏi có ~20 mục đạt ngưỡng 0.5, giống dữ liệu thật hơn). Bảng phần 1 ở trên đo trên dữ liệu ngẫu nhiên thuần (gần như không có mục nào đạt ngưỡng); số của bảng đó không còn trong json.
Máy dùng chung với phiên khác nên số dao động; chạy lại bằng cùng lệnh.

| Bản ghi | Câu hỏi | Đường cũ: card + CPU lọc (ms) | Đường mới: card lọc (ms) | Bản CPU thuần (ms) |
|---|---|---|---|---|
| 20k | 1 | 0.9 | 1.0 | 4.9 |
| 20k | 32 | 11.1 | 3.6 | 14.3 |
| 20k | 256 | 81.5 | 21.9 | 38.1 |
| 100k | 1 | 2.7 | 1.8 | 18.4 |
| 100k | 32 | 36.3 | 6.5 | 48.3 |
| 100k | 256 | 306.6 | 56.6 | 171.0 |

- Lô lớn nhanh gấp 3–5 lần đường cũ và nhanh hơn CPU thuần; truy vấn lẻ gần như không đổi.
- Kết quả giống bản CPU (cột `hits_match` trong json đúng ở mọi dòng) và có test riêng (`HitsTest`).
- Cách làm: mỗi luồng duyệt một phần hàng điểm (xen kẽ để đọc liền nhau) và giữ tối đa 4 mục đạt ngưỡng. Hàng nào có luồng vượt 4 (ngưỡng quá thấp, nhiều mục) thì tính lại bằng đường đầy đủ — vẫn đúng nhưng mất lợi thế, và nếu hầu hết hàng đều vậy thì chậm hơn đường cũ chút ít (tính hai lần).
- Ngôn ngữ kernel của Synbit không có phép chia số nguyên, nên bảng "luồng nào thuộc câu hỏi nào" được tải sẵn từ CPU.
- Mới dùng khi dựng/sửa bảng cạnh theo lô; phần ghi từng bản ghi vẫn dùng cả hàng điểm vì còn cần điểm với mọi bản ghi để cập nhật danh sách của bản ghi khác.
- Chưa đo trên card/máy khác.
