# Đo 64 – 1.024 kết nối cùng lúc (2026-12-15)

Số gốc: [concurrency_many.json](concurrency_many.json). Chạy lại:
`python bench/concurrency_bench.py --records 20000 --seconds 4 --clients 64 256 1024 --workloads expand search mixed --out results/concurrency_many.json`

Cách đo giống [concurrency.md](concurrency.md) (vòng kín, mỗi người gọi một kết nối giữ nguyên, phía
gọi chia ra tối đa 20 tiến trình). 20.000 bản ghi, 384 chiều, CPU, Windows 11, i5-13600K (20 luồng),
Python 3.14.5. **Máy dùng chung với phiên khác (CPU và bộ nhớ bận)**: đọc theo bậc độ lớn; chạy
thêm ở phía gọi cũng ăn CPU của chính máy này, nên p99 ở 1.024 kết nối có phần là do phía đo.

| Việc | Kết nối | Yêu cầu/giây | p50 (ms) | p99 (ms) | Lỗi |
|---|---:|---:|---:|---:|---:|
| expand | 64 | 2.263 | 28 | 41 | 0 |
| expand | 256 | 2.414 | 102 | 393 | 0 |
| expand | 1.024 | 2.286 | 429 | 2.157 | 0 |
| search | 64 | 767 | 85 | 130 | 0 |
| search | 256 | 809 | 328 | 891 | 0 |
| search | 1.024 | 870 | 1.470 | 3.342 | 0 |
| mixed (90% duyệt, 10% sửa) | 64 | 1.189 | 47 | 169 | 0 |
| mixed | 256 | 1.423 | 125 | 945 | 0 |
| mixed | 1.024 | 1.378 | 563 | 3.312 | 40 (lần 2: 3) |

## Đọc kết quả

- **Thông lượng đi ngang từ 64 đến 1.024 kết nối, không sập**: máy chủ bão hoà ở 4 người gọi rồi
  chỉ xếp hàng dài thêm; độ trễ tăng gần tỉ lệ số kết nối (đúng quy luật hàng đợi một luồng xử lý).
- **Tìm (`search`) bị chặn bởi tính toán, không phải bởi số kết nối**: ~700–850 yêu cầu/giây, mỗi
  cái ~1,4 ms trên CPU, và các câu hỏi chạy lần lượt (cỡ nhóm trung vị 1). Muốn tăng cần tính nhiều
  câu cùng lúc (lô trên card đã có) hoặc cho nhiều luồng đọc chạy song song; **chưa làm** vì cần giữ
  quan hệ đọc–ghi đúng thứ tự.
- **Nghi vấn "search tụt một nửa ở 64"** của lần đo trước: đo lại cùng lượt ở 4/16/32/64 người gọi
  cho 699/690/679/842 yêu cầu/giây, không tụt; lần cũ khớp với lúc máy bận.
- **Lỗi duy nhất: `ConnectionRefusedError` lúc 1.024 kết nối cùng mở một lượt** (40 và 3 trên
  ~5.500 yêu cầu ở hai lần đo; 0 lỗi ở 512). Là cơn bão kết nối ban đầu tràn hàng chờ chấp nhận
  của hệ điều hành (hàng chờ của máy chủ đã đặt tối đa). Sau khi nối xong thì không còn lỗi. Phía gọi
  nên thử nối lại có chờ; **chưa sửa phía máy chủ**.
- **Chưa đo**: nhiều hơn 1.024 kết nối; máy chủ trên Linux ở số kết nối này; card (CUDA) ở số kết nối
  này (chỉ đo CPU lần này).
