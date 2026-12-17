# Thuật toán đồ thị chạy trên bảng cạnh (PageRank, đường ngắn nhất, thành phần liên thông)

Nguồn thô: `results/graph_100k.json`, `results/graph_1m.json`, `results/graph_order.json`. Mã: `syngraph/graph.py`, `bench/graph_bench.py`, `bench/graph_order_bench.py`. Kiểm thử: `tests/test_graph.py`.

## Cách đo
- Chạy lại: `SYNBIT_PATH=<synbit> OPENBLAS_NUM_THREADS=6 python bench/graph_bench.py 100000 1000000 --out results/graph_1m.json`.
- Bảng cạnh dựng thẳng (không tính từ vector, vì dựng bảng 1 triệu bản ghi mất hàng phút): mỗi nút K=16 láng giềng, 3/4 nằm trong cùng "khu" 64 dòng liền nhau, 1/4 ngẫu nhiên xa; trọng số ngẫu nhiên trong [0,7; 1); hạt giống 7.
- Thời gian = trung vị 5 lần sau 1 lần chạy nóng. PageRank 20 vòng, `tolerance=0` (luôn chạy đủ 20 vòng cho công bằng). "Chỉ mục" = lần dựng đầu (một lần, sau đó dùng lại đến khi bảng cạnh/liên kết đổi).
- Máy: i5-13600K, RTX 4070, Windows 11, Python 3.14.5, NumPy 2.5.5, 6 luồng BLAS. Máy dùng chung với phiên khác nên số có thể lệch vài chục phần trăm.
- Hai đường: **NumPy trên CPU** (bản chuẩn, độ chính xác kép) và **kernel SynBit trên card** (cùng kernel chạy được trên CPU qua SynBit, giống từng bit).

## Kết quả (ms)
| Số nút | Việc | CPU (NumPy) | Card (kernel) | Nhanh hơn |
|---:|---|---:|---:|---:|
| 100.000 | PageRank 20 vòng | 435 | 52 | 8,3× |
| 100.000 | Thành phần liên thông | 90 | 4,8 | 19× |
| 100.000 | Đường ngắn nhất (5 bước) | 22,9 | 2,2 | 10× |
| 100.000 | Dựng chỉ mục (một lần) | 216 | 249 | – |
| 1.000.000 | PageRank 20 vòng | 6.533 | 716 | 9,1× |
| 1.000.000 | Thành phần liên thông | 1.522 | 38 | 40× |
| 1.000.000 | Đường ngắn nhất (6 bước) | 425 | 11,3 | 38× |
| 1.000.000 | Dựng chỉ mục (một lần) | 2.480 | 3.486 | – |

Độ đúng trên cùng dữ liệu: thành phần và đường đi **giống hệt** giữa hai đường; điểm PageRank của 5 nút đầu lệch tối đa 1,3e-11 (100k) và 8,9e-13 (1M) giữa float32 trên card và float64 NumPy. Kiểm thử còn so với cài đặt Python thuần độc lập (power iteration, BFS, union-find) và kiểm card == CPU-SynBit từng bit (`KernelCardTest`).

## Thiết kế
- Cạnh lấy từ bảng K láng giềng gần nhất (mỗi quan hệ, lọc theo độ giống tối thiểu) và/hoặc liên kết người dùng khai; chọn bằng cùng `relations=` / `links=` / `direction=` như `expand`. Phạm vi (`allowed_keys`, `where`) ẩn cả nút lẫn cạnh ngoài phạm vi.
- Mọi kernel đọc theo **chỉ mục ngược** (mỗi nút đọc các cạnh đi vào, thứ tự cố định) nên không cần cộng nguyên tử: kết quả nguyên (khoảng cách, nhãn thành phần) chính xác, PageRank float32 giống hệt giữa card và SynBit-CPU.
- Chỉ mục dùng lại khi bảng cạnh và liên kết chưa đổi (khóa `id(bảng), version, links.version, ...`); có phạm vi thì dựng mới mỗi lần.
- Dựng chỉ mục từng chậm: `lexsort` hai khóa 7,6 s cho 16 triệu cạnh; đổi sang khóa int64 gộp (`chủ * n + khác`) + `argsort` ổn định còn 3,4 s, thứ tự y hệt → 1M nút từ 8,7 s xuống 2,5 s (CPU).

## Thứ tự đánh số nút có quan trọng không? (thử nghiệm chỉ mục, `graph_order.json`)
Cùng một đồ thị 1M nút, PageRank 20 vòng, ba cách đánh số:

| Cách đánh số | CPU (ms) | Card (ms) |
|---|---:|---:|
| Theo cụm (nút cùng khu nằm cạnh nhau) | 8.787 | 684 |
| Xáo trộn ngẫu nhiên | 8.638 | 1.390 |
| Xáo trộn rồi đánh lại theo thứ tự BFS | 7.955 | 744 |

- Trên card, đánh số lộn xộn làm chậm **2,0×** (đọc phân tán); đánh lại theo BFS khôi phục gần hết (744 so với 684 ms). Trên CPU NumPy không khác biệt rõ (chi phí nằm ở chỗ khác).
- Giá của việc đánh lại: 9,7 s (BFS viết bằng NumPy, chạy một lần) → có lãi sau khoảng 15 lần chạy PageRank 20 vòng trên card (mỗi lần tiết kiệm ~650 ms).
- **Quyết định: chưa đưa vào mặc định.** Lợi ích phụ thuộc thứ tự dòng thật của dữ liệu (bản ghi thêm theo thời gian thường đã có cụm nào đó) và chỉ có trên card. Đồ thị thử nghiệm là loại giãn nở (1/4 cạnh ngẫu nhiên) nên BFS theo tầng gần như chỉ khôi phục được thứ tự cũ; chưa thử trên đồ thị thật. Mã thử nghiệm ở `bench/graph_order_bench.py`.

## Chưa làm / hạn chế
- Dữ liệu thử là nhân tạo; chưa đo trên đồ thị thật. Đã thử một nút hub nhân tạo ở [pulse_energy.md](pulse_energy.md).
- PageRank trên card dùng float32. Nút bậc rất cao làm một luồng chạy lâu; có thể chia cạnh cho nhiều luồng bằng `split_hubs=N` (tùy chọn, đổi thứ tự cộng). Các số ở trên là của bản cũ; bản mới (vòng giữ trên card) xem [pulse_energy.md](pulse_energy.md).
- Chỉ mục dựng trên CPU (3,5 s ở 1M nút, trong đó nhiều là sắp xếp); chưa dựng trên card.
