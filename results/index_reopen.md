# Mở lại kho khi chỉ mục tìm gần đúng đã được lưu (2026-12-15)

Số gốc: [index_reopen.json](index_reopen.json). Chạy lại: `python bench/index_reopen_bench.py --counts 100000 200000 400000`.

## Cách đo
- Dữ liệu giả lập (hạt giống 7), một trường vector 128 chiều, nạp gần đúng, chỉ mục `Ivf()` mặc
  định. Kho lưu ở thư mục tạm; đóng rồi mở lại 3 lần, lấy trung vị (giây).
- Máy: Windows 11, i5-13600K, NVMe, Python 3.14.5, NumPy 2.5; máy dùng chung với phiên khác.
- Chỉ mục nằm trong bản chụp kho (các mảng tâm cụm / danh sách dòng), nên "mở lại" đã gồm việc đọc nó.

## Kết quả

| Số bản ghi | Dựng chỉ mục từ đầu (s) | Mở lại kho, chỉ mục đã lưu (s) | Mở lại gọi `ensure_index` (s) |
|---:|---:|---:|---:|
| 100.000 | 2,5 | 0,43 | 0,38 |
| 200.000 | 6,5 | 2,07 | 1,73 |
| 400.000 | 12,7 | 2,60 | 2,58 |

## Đọc kết quả
- **Mở lại không phải dựng lại**: `ensure_index` thấy chỉ mục đã lưu cùng cài đặt thì dùng lại (cờ
  `restored`), không tốn thêm so với chỉ mở kho. Dựng lại sẽ cộng thêm 2,5–13 s mỗi trường ở cỡ này
  (ở 1 triệu × 768 chiều lần đo trước tốn 29 s: [scale_1m.md](scale_1m.md)).
- Đổi cài đặt (số cụm...) thì dựng lại và lưu bản mới; chỉ mục lưu hỏng bị từ chối (báo `CorruptStore`),
  không bị bỏ qua lặng lẽ. Kiểm thử: `tests/test_search_index.py`.
- Bản ghi thêm/sửa sau lúc dựng nằm trong danh sách "đã đổi" cũng được lưu, nên tìm vẫn thấy sau mất
  điện (kiểm thử `test_a_write_after_the_build_is_found_after_a_crash`).
- Chênh 0,05–0,3 s giữa hai cột cuối là nhiễu của máy dùng chung, không phải chi phí của `ensure_index`.
- **Chưa đo** ở 1 triệu × 768 chiều (đĩa và bộ nhớ máy đang bận).
