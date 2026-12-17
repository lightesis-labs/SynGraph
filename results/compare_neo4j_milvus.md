# So sánh công bằng: synGraph, Neo4j, Milvus (100.000 bản ghi × 128 chiều)

Dự án đo nằm ngoài kho này: `H:\synGraph-compare` (xem README ở đó để chạy lại: quy tắc công bằng, lệnh, phiên bản).
Dữ liệu `clustered` 100k × 128, 1.547.024 cạnh (trung bình 15,5 cạnh/nút, ngưỡng 0,8, K=16), 1000 câu hỏi, hạt giống 1.
Máy: RTX 4070, i5-13600K, Windows 11, Docker Desktop (Neo4j 5.26 và Milvus 2.6.22 standalone, mỗi cái giới hạn 6 GB).
Đáp án chuẩn tính bằng NumPy thuần. Tất cả số liệu là p50 (ms) nếu không ghi khác.

## Tìm kiếm vector (top-10)

| Hệ thống | 1 câu | recall@10 | lô 100 câu (câu/giây) | 8 luồng (câu/giây) |
|---|---|---|---|---|
| NumPy (chuẩn) | 4,4 | 1,000 | 1.541 | 391 |
| **synGraph GPU (sau khi sửa)** | **1,22** | 1,000 | **13.473** (trước sửa: 804) | 654–706 |
| synGraph CPU (chạy lại, máy yên) | 3,57 (p95 5,2) | 1,000 | 295 | 428 |
| Milvus FLAT | 16,8 | 1,000 | 1.774 | 323 |
| Milvus HNSW | 4,5–5,2 | 0,999–1,000 | 5.400–8.300 | 1.078 |
| Neo4j (HNSW) | 3,35 | 0,897 | 301 | 529 |

## Duyệt đồ thị 2 bước (300 hạt giống; tất cả đều khớp đáp án chuẩn 100%)

| Hệ thống | 1 lần | lô 100 (lần/giây) |
|---|---|---|
| synGraph GPU | 0,115 | ~38.500 |
| synGraph CPU | 0,104–0,127 | 3.600–7.200 |
| Neo4j (cạnh dựng sẵn + Cypher) | 2,63 | 3.338 |
| Milvus HNSW (nhiều lần tìm liền) | 15,3 | 61 |
| Milvus FLAT | 68 | — |

## Ghi (p50, ms)

| Hệ thống | thêm lẻ | thêm lô 256 (s) | sửa | xoá | nạp ban đầu |
|---|---|---|---|---|---|
| synGraph GPU | 1,2 | 0,26 | 4,6–4,9 | 3,6 | 4,9–7,6 s |
| synGraph CPU | 3,4 (lần đầu 13,9, máy nhiễu) | 0,33 | 17–48 | 11–16 | 30–78 s |
| Milvus FLAT / HNSW | 5,3 / 5,0 | — | 8,6 / 5,1 | 6,9 / 4,8 | — |
| Neo4j | 21,1 | 5,2 | 33,9 | 7,4 | 115 s |

Mọi hệ thống: bản ghi vừa thêm thấy được ngay (1,0).

## Phát hiện và việc đã làm

1. **Lỗi hiệu năng, đã sửa:** `search_many` mặc định gọi card từng câu một (1,2 ms/câu, lô 100 mất 124 ms) dù nhân của card cho điểm giống hệt từng bit bất kể cỡ lô. Nay máy tính khai báo `batch_bit_exact` (chỉ card là đúng) và `search_many` tính cả lô một lần: lô 100 từ 124 ms xuống 7,4 ms (16,7 lần), **kết quả vẫn giống hệt từng bit** (khóa và điểm). CPU giữ đường từng câu vì BLAS đổi thứ tự cộng theo cỡ lô (lệch ~1e-7), muốn nhanh phải bật `fast=True`. Kiểm thử: `tests/test_card_write.py::test_search_many_scores_whole_batch_on_card_with_identical_bits` (đỏ trước sửa: card bị gọi 37 lần; xanh sau sửa: 1 lần), cả bộ 316 bài đạt. Thử phá: lô 1500 câu (vượt khối 664), limit 300 (> top_limit), lọc khóa (kể cả rỗng), có dòng đã xoá, ngưỡng 0,95, lô rỗng — đều giống từng câu một.
2. **"CPU không ổn định" không tái hiện:** lần đo đầu cho synGraph CPU 9,6 ms (p95 26 ms) nhưng chạy lại lúc máy yên chỉ 3,57 ms (p95 5,2); đo riêng thành phần: nhân ma trận chiếm ~2,6/3,9 ms, độ trễ không có đỉnh nhọn. Kết luận: nhiễu từ tiến trình khác (container, GPU dùng chung), không phải lỗi mã. Thử cách chọn top-k khác chỉ tiết kiệm ≤0,3 ms nên không đổi (kết quả âm tính).
3. **Còn có thể tối ưu (chưa làm):** (a) một lần tìm lẻ trên card tốn ~1,2 ms, hầu hết là 4 lần chạy nhân + 4 lần đồng bộ + 7 lần tải về; gộp bước chọn top-k thành ít bước hơn sẽ giảm. (b) 8 luồng đồng thời trên card (~650–700 câu/giây) bị khoá tuần tự; có thể gộp câu hỏi của nhiều luồng thành một lô. (c) Ở 100k, synGraph GPU (quét toàn bộ, chính xác) nhanh hơn Milvus HNSW (gần đúng) theo lô; ở quy mô lớn hơn nhiều chỉ mục gần đúng có thể thắng lại — chưa đo 1M. (d) chưa có bản synGraph qua máy chủ HTTP để so cùng điều kiện mạng.

## Chưa kiểm chứng được

Dữ liệu `diffuse`; số liệu trên máy khác. Kết luận ở đây chỉ đúng cho 100k × 128 dữ liệu tổng hợp, một máy, synGraph chạy cùng tiến trình.

**Đã đo sau đó ở một triệu vector thật × 768 chiều.** Cả ba hệ được gọi qua mạng nội bộ. Lượt cập nhật ngày 2026-12-17 cho thấy khi bật sáu tiến trình đọc CPU và có 64 người hỏi, synGraph xử lý được số câu đi 2 bước gấp 4,7–4,8 lần và số câu tìm đường ngắn nhất gấp 1,5–1,6 lần so với số Neo4j từ lượt trước. [Báo cáo ở một triệu nút](compare_1m.md).
