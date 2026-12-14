# Thêm, sửa, xóa, lưu bảng cạnh (2026-12-12)

Mã đo: `bench/update_bench.py` -> `results/updates.json`. Dữ liệu nhân tạo 20.000 bản ghi × 3 vector 1024 chiều, K=16, trung vị 100 thao tác, CPU (NumPy), Windows 11, Python 3.14.

| Việc | Thời gian |
|---|---:|
| Nạp lần đầu, tính một lượt (`EdgeStore.build`) | 15 s |
| Thêm 1 bản ghi | 38 ms |
| Sửa 1 bản ghi | 37 ms |
| Xóa 1 bản ghi | 2,6 ms |
| Lưu cả kho ra đĩa (246 MB) | 0,36 s |
| Mở lại | 0,30 s |

Sau 100 lần thêm, 100 lần sửa, 100 lần xóa: 80.000/80.000 danh sách trùng với tính lại từ đầu.

## Điều rút ra
- Thêm/sửa tốn chủ yếu ở việc quét toàn bộ vector (8 lượt quét mỗi bản ghi), nên tăng tuyến tính theo số bản ghi: ước chừng 2 giây mỗi bản ghi ở 1 triệu (**suy ra, chưa đo**). Hướng giảm: dùng chung lượt quét cho cặp quan hệ đối xứng (còn một nửa), quét trên card.
- **Kết quả âm:** nạp 20.000 bản ghi bằng cách thêm từng cái mất 394 s, chậm khoảng 25 lần so với tính một lượt. Nạp lần đầu phải dùng `EdgeStore.build`.

## Giới hạn
- Lưu là ghi lại toàn bộ tệp, chưa có nhật ký ghi thêm: tiến trình chết thì mất các thay đổi sau lần lưu cuối.
- Chưa hỗ trợ nhiều luồng cùng ghi.
- Hai bản ghi có độ giống bằng nhau ở mép top K (ví dụ nội dung trùng nhau) thì giữ bản nào phụ thuộc làm tròn số; cả hai đều đúng.
