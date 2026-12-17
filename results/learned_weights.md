# Trọng số học được trên liên kết (giai đoạn P3)

Ngày: 2026-12-15. Mã: `syngraph/learning.py`, `syngraph/links.py`, `syngraph/durable.py`, `server/app.py`. Kiểm thử: `tests/test_learning.py` (19 ca), thêm vào `tests/test_replica.py`.

## Ý tưởng

Người dùng khai báo liên kết với trọng số `w` (0 < w ≤ 1). Lớp này thêm một **hệ số** `c` cho từng liên kết (nguồn, đích, loại). Trọng số dùng khi duyệt, PageRank, chia nhóm là `min(1, w × c)`. Trọng số khai báo không bị ghi đè, nên luôn quay về được.

| Quy tắc | Giá trị | Lý do |
|---|---|---|
| Khoảng hệ số | 0,25 đến 4 | Chặn việc tự củng cố vô hạn |
| Khi nào được đổi | Chỉ khi có `evidence` (chuỗi không rỗng nói ai/cái gì xác nhận) | Hệ thống không tự khen mình |
| Công thức | `c ← kẹp(c + tốc độ × tín hiệu)`; tín hiệu trong [-1, 1], tốc độ mặc định 0,1 | Đơn giản, dễ kiểm |
| Suy giảm | Người gọi chủ động gọi, kéo mọi `c` về 1 theo một tỉ lệ | Không theo đồng hồ, nên chạy lại nhật ký ra đúng kết quả cũ |
| Phiên bản | Mỗi thay đổi tăng `version`, giữ giá trị cũ (64 phiên bản gần nhất) | Quay lui được |
| Khai lại / xóa liên kết | Hệ số của liên kết đó bị bỏ | Tránh hệ số "mồ côi" gắn vào liên kết khác |

## Cách dùng

```python
store.reinforce([("a", "b", "gây_ra", +1)], evidence="bác sĩ xác nhận", rate=0.2)
store.decay_learned(0.1)        # kéo mọi hệ số về 1 một phần mười
store.rollback_learned(3)       # về đúng trạng thái ở phiên bản 3
store.learned_info()            # {"version", "links", "history": [(phiên bản, bằng chứng, số liên kết)]}
```

Máy chủ: `POST /links/feedback` (quyền ghi, bị giới hạn theo phạm vi mã như `/links`), còn `/links/decay`, `/links/rollback`, `/links/learned` chỉ quản trị viên (vì đổi trạng thái chung). `GET /records/<khóa>/links` trả trọng số đang dùng.

## Bền vững và an toàn

- Mỗi thao tác là một dòng nhật ký (`LEARN`) ghi cả **tốc độ** đã dùng, nên đổi tốc độ mặc định sau này không làm chạy lại nhật ký ra kết quả khác (có kiểm thử).
- Dữ liệu sai bị từ chối trước khi ghi nhật ký (bằng chứng rỗng, liên kết không tồn tại, tín hiệu ngoài [-1, 1], trùng trong một lô, phiên bản ngoài lịch sử).
- Bản chụp có thêm mục `learned`; bản chụp cũ không có mục này vẫn mở được (phiên bản 0). Máy sao chép nhận thao tác này qua cùng đường nhật ký.
- Kết quả trên card và CPU vẫn giống từng bit: hệ số được áp ở phía máy chủ trước khi chuyển bảng cạnh lên card.

## Giới hạn (cần biết)

1. **Chưa chứng minh làm câu trả lời tốt hơn.** Đây mới là cơ chế, chưa phải kết quả. Phép thử chấp nhận của P3 (chạy lại nhật ký câu hỏi thật, so có/không có lớp này) chưa làm vì chưa có nhật ký của ứng dụng đầu tiên.
2. **Chỉ liên kết khai báo có hệ số.** Cạnh "giống nhau" tính sẵn thì không.
3. **Chương trình cũ không đọc được nhật ký có thao tác `LEARN`** (mở kho đã học bằng bản cũ báo lỗi "thao tác nhật ký không rõ", không đọc nhầm).
4. Đọc liên kết của một nút khi có hệ số tạo một bảng mới theo số liên kết của nút đó; nút có hàng triệu liên kết sẽ chậm hơn một chút. Chưa đo riêng.
5. Hệ số trong khoảng 1e-6 quanh 1 được coi là 1 và bỏ khỏi bảng.
