# Duyệt nhiều tập hạt giống một lần (`expand_many`) (2026-12-14)

**Cách đo:** `python bench/expand_many_bench.py` (ghi [expand_many.json](expand_many.json)). 20.000 bản ghi × 1024 chiều, k=16, dữ liệu nhân tạo của `bench/synthetic.py`, hạt giống seed 7. Lấy 512 câu hỏi, mỗi câu lấy 5 kết quả `search` làm tập hạt giống (2.369 hạt giống khác nhau, nên các tập chồng lên nhau). Trung vị 3 lần, CPU, Windows 11, i5-13600K.

| Cách | Thời gian | Kết quả |
|---|---|---|
| Gọi `expand()` 512 lần | 0,169 s | |
| `expand_many()` một lần | 0,176 s | giống hệt từng phần tử |

**Kết quả âm:** gộp lô **không** nhanh hơn trong thư viện (0,96 lần). Lý do: danh sách láng giềng đọc thẳng từ bảng cạnh trong RAM, vốn đã rẻ; nhớ tạm danh sách dùng chung tốn ngang phần tiết kiệm. Chỉ có lợi khi nhiều nút phải quét dự phòng (bảng thiếu cạnh) — chưa đo.

**Vẫn giữ `expand_many`/`POST /expand/batch` vì:** một yêu cầu HTTP thay cho hàng trăm yêu cầu (bớt chi phí mạng, mã hóa JSON, xác thực). Phần lợi này **chưa đo**.
