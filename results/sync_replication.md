# Sao chép bán đồng bộ: giá một lần ghi (2026-12-15)

Số gốc: [sync_replication.json](sync_replication.json). Chạy lại: `python bench/sync_write_bench.py --writes 300`.

## Cách đo
- Một người ghi lần lượt 300 lệnh PUT (một bản ghi mỗi lần). Máy chính và máy dự phòng chạy cùng một
  máy, qua loopback: **không phải mạng thật**, nên giá chờ qua mạng thật sẽ cao hơn bằng thời gian đi về.
- Ba cấu hình: (1) máy chính một mình; (2) có máy dự phòng, ghi không chờ; (3) có máy dự phòng, mỗi
  lần ghi chờ 1 xác nhận (`replication.wait_for = 1`).
- Máy: Windows 11, i5-13600K, Python 3.14.5, NumPy 2.5; máy dùng chung với phiên khác.

## Kết quả

| Cấu hình | Trung vị (ms) | p99 (ms) |
|---|---:|---:|
| Máy chính một mình | 3,09 | 25,4 |
| Có dự phòng, không chờ | 4,77 | 26,8 |
| Có dự phòng, chờ 1 xác nhận | 8,48 | 36,6 |

## Đọc kết quả
- Chờ một xác nhận thêm khoảng **3,7 ms** so với không chờ (≈ 5,4 ms so với chạy một mình) trên
  loopback. Đổi lại: khi máy chính báo đã ghi, bản ghi đã nằm trên máy dự phòng, nên mất máy chính
  không mất bản ghi đã báo thành công.
- Nếu hết thời gian chờ (`timeout_seconds`), máy chính trả **503** "đã lưu ở máy này nhưng chưa đủ máy
  dự phòng xác nhận": dữ liệu vẫn nằm trên máy chính (xem `docs/SU_DUNG.md`).
- **Chưa đo**: qua mạng thật, nhiều người ghi cùng lúc, máy dự phòng chậm hoặc đứt giữa chừng
  (có kiểm thử cho trường hợp đứt/hết hạn trong `tests/test_replica.py`).
