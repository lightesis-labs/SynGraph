# Đọc ngẫu nhiên từ ổ đĩa: một luồng so với nhiều luồng (2026-12-14)

**Câu hỏi:** nếu sau này vector hoặc bảng cạnh nằm trên đĩa thay vì RAM, đọc nhiều chỗ cùng lúc có nhanh hơn đọc lần lượt không, và nhanh hơn bao nhiêu.

**Cách đo:** `bench/disk_read_bench.py <thư_mục> 2 <kết_quả.json>`. Tạo tệp ngẫu nhiên 2 GiB, mở bằng `FILE_FLAG_NO_BUFFERING` (bỏ bộ nhớ đệm của Windows), đọc ngẫu nhiên khối 4 KB (16.000 lần) và 64 KB (8.000 lần), chia đều cho 1–32 luồng; mỗi luồng có tay cầm tệp riêng. Lấy trung vị 3 lần. Tệp thử bị xóa khi xong.

**Máy:** Windows 11, Core i5-13600K, RAM 48 GB. C: NVMe Samsung 512 GB; H: NVMe WD SN570 1 TB. Số thô: [disk/disk_read_C.json](disk/disk_read_C.json), [disk/disk_read_H.json](disk/disk_read_H.json).

| Khối | Luồng | C: lần đọc/giây | C: MB/s | H: lần đọc/giây | H: MB/s |
|---|---|---|---|---|---|
| 4 KB | 1 | 10.973 | 45 | 7.746 | 32 |
| 4 KB | 4 | 43.184 | 177 | 31.269 | 128 |
| 4 KB | 8 | 60.025 | 246 | 52.572 | 215 |
| 4 KB | 32 | 57.696 | 236 | 54.883 | 225 |
| 64 KB | 1 | 7.121 | 467 | 6.181 | 405 |
| 64 KB | 8 | 43.201 | 2.831 | 36.762 | 2.409 |
| 64 KB | 16 | 54.389 | 3.564 | 46.681 | 3.059 |

## Đọc kết quả

- **Đọc song song nhanh hơn 5–7 lần** so với đọc lần lượt, trên cả hai ổ. Một luồng chỉ đạt ~0,1 ms mỗi lần đọc; 8 luồng đạt ~55.000–60.000 lần/giây.
- Khối 4 KB dừng tăng ở khoảng 8 luồng (~55–60 nghìn lần/giây). Mức trần này **có thể do chính chương trình đo bằng Python** (mỗi lần đọc phải qua ctypes và khóa GIL), không hẳn do ổ; công cụ viết bằng C có thể thấy cao hơn. Chưa đo bằng công cụ khác.
- Khối 64 KB lên tới ~3,1–3,6 GB/s ở 16 luồng, gần tốc độ tối đa của ổ.

## Hệ quả cho thiết kế

- Hiện kho vẫn giữ bảng cạnh và khóa trong RAM; vector nằm trong tệp ánh xạ bộ nhớ và thường đã được hệ điều hành giữ trong RAM. Nên **chưa** cần đường đọc đĩa song song cho kho hiện tại.
- Khi làm bảng cạnh trên đĩa (dữ liệu lớn hơn RAM): mỗi bước duyệt phải gửi **cùng lúc** mọi lần đọc của các nút trong bước đó (≥ 8 yêu cầu đang chờ), không đọc từng nút một. Đọc lần lượt thì một chuỗi 1.000 lần đọc mất ~0,1 s; song song ~0,02 s.
- Gom các dòng của cùng một nút vào khối liền nhau (≥ 64 KB khi có thể) để tận dụng băng thông.

**Chưa đo:** đường đọc thật của kho khi dữ liệu không nằm trong RAM; Linux (io_uring); máy biên thật.
