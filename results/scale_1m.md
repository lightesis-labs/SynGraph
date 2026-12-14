# synGraph ở 1 triệu bản ghi (đo 2026-12-14)

Số gốc: [scale_1m.json](scale_1m.json). Bộ đo: `bench/scale_1m_bench.py`.

## Cách đo

- Dữ liệu: 1.000.000 vector Cohere thật, 768 chiều, float32 đã chuẩn hoá; 1.000 câu hỏi và đáp án
  công bố kèm bộ dữ liệu.
- Cấu hình: một quan hệ `text → text`, K = 16, ngưỡng cạnh 0,8, 2 bước, beam 8, mỗi nút 8 láng
  giềng, 20 kết quả. Dựng bảng bằng đường gần đúng (`Ivf(probes=8)`, seed 0).
- Máy: Windows 11, i5-13600K (`OPENBLAS_NUM_THREADS=6`), 48 GB RAM, NVMe, RTX 4070 12 GB
  (driver 610.88), Python 3.14.5, NumPy 2.5.5.
- **Máy không rảnh:** card bận ~95% vì phiên khác, CPU cũng có việc khác (một phần là kiểm thử của
  chính dự án). Thời gian chỉ nên đọc theo bậc độ lớn; tỉ lệ sót không bị ảnh hưởng.

```
python bench/scale_1m_bench.py --data <thư mục cohere> --store <thư mục trống> --cuda
```

## Kết quả

| Việc | Số đo |
|---|---|
| Nạp và dựng bảng cạnh (gần đúng) | 877 s (~15 phút) |
| Bảng cạnh trong RAM | 135 MB (vector gốc 3,07 GB, nằm trên đĩa) |
| Cạnh trung bình mỗi bản ghi / danh sách bị cắt ở K | 15,3 / 92% |
| Bảng gần đúng so với quét toàn bộ (100 bản ghi, 1.558 cạnh) | giữ được **83%** cạnh thật |
| Duyệt 2 bước (trung vị / p95) | 0,12 / 0,16 ms; kèm đường đi 0,13 / 0,18 ms |
| Tìm chính xác trên CPU | 231 / 252 ms |
| Tìm chính xác trên card | 118 / 131 ms; khớp đáp án công bố 100% |
| Sửa một bản ghi (CPU) | 426 / 628 ms |
| Sửa một bản ghi (card) | 154 / 871 ms |
| Thêm một liên kết | 0,45 / 0,64 ms |
| Một trang 1.000 khoá | 42 ms |
| Đóng / mở lại | 0,7 s / 5,5 s (chưa gồm dựng lại chỉ mục) |
| Làm ấm card | 12 s |

## Tìm gần đúng (chỉ mục 1.000 cụm, dựng 29 s)

| `probes` | Trúng top-10 | Trung vị | p95 |
|---|---|---|---|
| 1 | 42,5% | 2,7 ms | 6,2 ms |
| 4 | 71,5% | 9,0 ms | 15,7 ms |
| 8 | 82,5% | 20,9 ms | 33,4 ms |
| 16 | 89,8% | 40,6 ms | 67,5 ms |
| 32 | 95,1% | 68,0 ms | 114,7 ms |
| 64 | 98,0% | 123,4 ms | 170,7 ms |

## Đọc kết quả

- **Duyệt đồ thị không chậm đi theo số bản ghi** (0,12 ms ở cả 20 nghìn lẫn 1 triệu), vì chỉ đọc bảng.
- **Tìm gần đúng ở đây chưa tốt.** Muốn trúng 98% phải mất ~120 ms, ngang quét chính xác trên card.
  Nó chỉ có ích khi chạy CPU và chấp nhận sót (ví dụ 90% với 41 ms). Chỉ mục theo cụm đơn giản này
  không cạnh tranh được với chỉ mục đồ thị của CSDL vector chuyên dụng; chưa so trực tiếp.
- **Bảng cạnh dựng gần đúng sót 17% cạnh** ở cỡ này. Dựng chính xác 1 triệu chưa đo (chi phí tăng
  theo bình phương số bản ghi).
- **Ghi là điểm yếu nhất:** vài trăm mili giây mỗi bản ghi, vì mỗi lần ghi quét toàn bộ.
- Bộ đo chưa đo ghi theo lô và truy cập đồng thời ở cỡ này.

## Hai điều phát hiện trong lúc đo

- **Ngưỡng phải chọn theo mô hình nhúng.** Với bộ Cohere này, tỉ lệ cặp bản ghi ngẫu nhiên có
  cosine đạt ngưỡng là: ≥0,6: 99%; ≥0,65: 90%; ≥0,7: 62%; ≥0,75: 23%; ≥0,8: 3,4%. Ngưỡng 0,7 làm
  gần như mọi cặp đều "giống nhau".
- **Đã sửa một chỗ chậm:** khi ghi một bản ghi, kho lặp bằng Python qua mọi bản ghi đạt ngưỡng để
  xem có nên chèn cạnh không. Lọc trước bằng NumPy (bỏ các danh sách đã đầy mà mục cuối mạnh hơn)
  cho kết quả y hệt; ở 20.000 bản ghi, ngưỡng 0,7, 10 lần sửa giảm từ 1,14 s còn 0,2 s.
