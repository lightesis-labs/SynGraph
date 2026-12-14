# Số đo ghi theo lô (2026-12-13)

Cách đo: `bench/batch_write_bench.py --durable`, hạt giống 7, k=16, 3 lần lặp xen kẽ thứ tự ghi lẻ/ghi lô, lấy trung vị. Kho bền ép đĩa thật; thời gian chỉ tính các lần `upsert`/`upsert_many` (không tính nạp ban đầu, khởi động card hay bước so điểm). Máy: i5-13600K, RTX 4070 (driver 610.88), Windows 11, Python 3.14.5, NumPy 2.5.5, `OPENBLAS_NUM_THREADS=6`, đã đặt chế độ hiệu năng cho tiến trình. Số đầy đủ: `batch_cpu.json`, `batch_cuda.json`, `batch_cuda_20k.json`.

Lệnh: `python bench/batch_write_bench.py --durable --compute cpu|cuda --rows N --dim D --batch B --output results/<tên>.json`.

| Cấu hình | Việc | Ghi lẻ | Ghi lô | Nhanh hơn |
|---|---|---|---|---|
| CPU, 5.000 bản ghi, chiều 256, lô 128 | thêm mới | 434 ms | 59 ms | 7,4 lần |
| CPU, như trên | sửa | 499 ms | 137 ms | 3,6 lần |
| CUDA, như trên | thêm mới | 604 ms | 87 ms | 7,0 lần |
| CUDA, như trên | sửa | 616 ms | 148 ms | 4,2 lần |
| CUDA, 20.000 bản ghi, chiều 1024, lô 256 | thêm mới | 1.718 ms | 292 ms | 5,9 lần |
| CUDA, như trên | sửa | 2.146 ms | 463 ms | 4,6 lần |

Điểm cạnh sau ghi lô lệch ghi lẻ tối đa 6,6e-7 trên CPU (khác thứ tự cộng số thực) và 0 trên CUDA; bài đo dừng nếu lệch quá 1e-5.

## Đọc kết quả

- Lợi chủ yếu đến từ ép đĩa một lần cho cả lô và tính cạnh theo khối thay vì từng bản ghi. Sửa lợi ít hơn thêm mới vì phải dựng lại các hàng chứa dòng bị sửa.
- Ở quy mô nhỏ, CUDA **không nhanh hơn CPU** (chi phí chép dữ liệu lên card); chưa có số đo cho lô lớn hơn hay quy mô một triệu bản ghi.
- Thử giết tiến trình thật (`tests/crash_batch_writer.py`) vẫn giữ đủ các lô đã báo thành công. Ghi lô không phải giao dịch tất cả-hoặc-không: chết giữa chừng có thể thấy một phần đầu lô (xem `docs/GHI_THEO_LO.md`).
- Chưa đo: một triệu bản ghi, ghi lô đồng thời với đọc, ảnh hưởng của chiều thấp hơn. P0 (đo trong ứng dụng đầu tiên) vẫn chưa đo.
