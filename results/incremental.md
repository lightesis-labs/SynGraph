# Thêm / sửa một bản ghi: quét hết kho hay chỉ chạm vài cụm (2026-12-15)

Số gốc: [incremental.json](incremental.json). Chạy lại: `python bench/incremental_bench.py --counts 50000 100000 200000`
(thêm `--cuda` để chạy bằng card).

## Cách đo

- Dữ liệu giả lập (seed cố định), 128 chiều, 3 trường, K = 16, ngưỡng cạnh 0,7. Hai kho dựng từ cùng
  một bảng nạp (nạp gần đúng); sau đó 50 bản ghi thêm mới và 50 bản ghi sửa được áp vào cả hai.
- "Chính xác" = mỗi lần ghi quét toàn bộ kho (mặc định, không đổi). "Gần đúng" = bật
  `Ivf(update_probes=N)` khi dựng chỉ mục: mỗi lần ghi chỉ chạm N cụm gần nhất.
- Độ đúng: `own` = tỉ lệ cạnh đúng trong danh sách của chính bản ghi vừa ghi (so với kho chính xác);
  `takers` = tỉ lệ bản ghi khác nhận bản ghi mới vào danh sách của họ mà kho gần đúng cũng tìm thấy.
- Máy: Windows 11, i5-13600K, CPU, Python 3.14, NumPy 2.5. Máy dùng chung với phiên khác (có lúc
  rất bận bộ nhớ): đọc theo bậc độ lớn. Thời gian là trung vị mỗi thao tác (ms).

## Kết quả (CPU)

| Số bản ghi | Cách | Thêm (ms) | Sửa (ms) | Độ đúng `own` |
|---:|---|---:|---:|---:|
| 50.000 | chính xác | 8,69 | 10,48 | 100% |
| 50.000 | probes 4 | 2,56 | 6,06 | 84,1% |
| 50.000 | probes 8 | 2,78 | 5,66 | 92,1% |
| 50.000 | probes 16 | 6,11 | 10,07 | 96,8% |
| 100.000 | chính xác | 12,70 | 18,44 | 100% |
| 100.000 | probes 4 | 2,21 | 8,94 | 76,4% |
| 100.000 | probes 8 | 4,77 | 15,32 | 85,7% |
| 100.000 | probes 16 | 12,09 | 21,31 | 92,9% |
| 200.000 | chính xác | 24,80 | 35,47 | 100% |
| 200.000 | probes 4 | 3,06 | 21,72 | 69,6% |
| 200.000 | probes 8 | 7,84 | 22,27 | 81,7% |
| 200.000 | probes 16 | 16,46 | 36,93 | 90,5% |

(Số đo probes 2 và các cỡ 20.000 có trong tệp JSON.)

## Đọc kết quả

- **Thêm** nhanh hơn 3–9 lần khi chạm ít cụm, đổi lại mất 8–30% cạnh đúng. Ở probes 16 thì gần như
  không còn lợi (cỡ 200.000: 16 ms so với 25 ms).
- **Sửa** lợi ít hơn (chỉ 1,2–2 lần ở probes 8): phần còn lại là việc gỡ cạnh cũ và tìm các bản ghi
  từng nhận bản ghi này, vốn không đi qua chỉ mục.
- **Độ đúng tụt khi kho lớn lên** với cùng số cụm chạm: dữ liệu giả lập này khó cho chia cụm (không có
  cụm thật). Dữ liệu thật (có cụm rõ) có thể tốt hơn nhưng **chưa đo**.
- Mặc định vẫn là quét hết (chính xác từng bit). Chế độ gần đúng chỉ bật khi dựng chỉ mục và được ghi
  trong nhật ký để chạy lại ra cùng kết quả.
- **Chưa đo ở 1 triệu** (mỗi lần dựng kho mất hàng chục phút ở cỡ này và máy đang thiếu bộ nhớ). Theo
  xu hướng trên, "chính xác" sẽ cỡ 0,15 s/bản ghi trên CPU; cần đo thật trước khi dựa vào.
