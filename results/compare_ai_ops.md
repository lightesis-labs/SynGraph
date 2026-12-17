# Tìm lai, chấm nhiều vector, chia nhóm: so với hệ khác (2026-12-15)

Số thô: `results/compare_ai_ops.json`. Mã đo: `H:\synGraph-compare\compare\ai_ops.py` (dự án đo riêng, chạy `sh run_ai_ops.sh`).

**Tóm lại (cập nhật lượt 2, cùng ngày):** chấm nhiều vector trên card hơn rõ; tìm lai ở 100.000 bản ghi **ngang** Milvus/Qdrant khi hỏi từng câu, và khi nhiều người hỏi cùng lúc thì máy chủ gom lại trả lời một lượt (nhanh hơn 2,4–6,5 lần so với từng câu, xem [ai_ops.md](ai_ops.md)); chia nhóm sau khi đưa cả vòng lặp lên card thì **nhanh hơn igraph Leiden 2,4–2,7 lần và Neo4j GDS khoảng 1,7–2,7 lần** ở 1 triệu nút.

## Cách đo
- i5-13600K, RTX 4070 (driver 610.88), Windows 11, Docker Desktop. Python 3.14.5, NumPy 2.5.5.
- Milvus 2.6.22 (bản CPU, giới hạn 6 GB), Qdrant 1.20.3 (CPU, 8 GB), Neo4j 5.26 + GDS 2.13.16 (10 GB), igraph 1.0.0, NetworkX 3.7. Mỗi lần chỉ bật một máy chủ.
- synGraph chạy cùng tiến trình; Milvus, Qdrant, Neo4j gọi qua mạng nội bộ máy (lợi cho synGraph).
- Đáp án chuẩn tính bằng NumPy độc lập. Độ trễ: từng câu một, chạy nóng 5 câu, lấy số giữa. Hạt giống 7, dữ liệu nhân tạo có cụm.
- Card và CPU dùng chung với việc khác trên máy (tải 9–57% khi đo) nên ghi **khoảng** của nhiều lượt: tìm lai 100.000 đo 5 lượt, 10.000 đo 2 lượt, chia nhóm 2–3 lượt. So sánh công bằng là so trong cùng một lượt.
- Từ lượt cuối, mã đo tắt cơ chế Windows tự hạ tốc tiến trình chạy nền (EcoQoS). Các lượt trước đó chưa tắt, nên phần chạy cùng tiến trình (synGraph, igraph, NetworkX) ở những lượt ấy có thể bị đo chậm hơn thật.

## Tìm lai (nghĩa + từ khóa), 10 kết quả, mỗi nguồn 50 ứng viên
Vector 128 chiều, văn bản 30 từ (50.000 từ, Zipf), 100 câu hỏi 4 từ. Số là thời gian giữa (ms).

| Hệ | 10.000 | trùng đáp án | 100.000 | trùng đáp án |
|---|---:|---:|---:|---:|
| synGraph card | 1,4–1,8 | 100% | **3,7–4,8** | 100% |
| synGraph CPU | 0,4–0,5 | 100% | 5,1–7,5 | 100% |
| Milvus FLAT | 6–9 | 100% | 7,4–49 | 100% |
| Milvus HNSW | 2,3–11 | 100% | **2,6–5,5** | 97–100% |
| Qdrant chính xác | 1,7–5,0 | 92% | 4,1–6,6 | 93% |
| Qdrant HNSW | 1,7–7,6 | 92% | 4,2–7,3 | 93% |

- Trước khi tăng tốc, lượt đầu đo synGraph card ra 24,7 ms (thua khoảng 8 lần). Một phần do điều kiện đo: chạy lại mã cũ trong cùng điều kiện với mã mới thì ra 8,2 ms, mã mới 3,0 ms (card); CPU 9,0 → 5,0 ms. Kết quả trả về giống hệt.
- Độ trễ đuôi (p95) của synGraph card dao động 9–23 ms, cao hơn Milvus HNSW và Qdrant (4–9 ms). Chưa tìm hiểu.
- Qdrant không có BM25 đầy đủ sẵn: phía đo tự tính trọng số từ, Qdrant nhân độ hiếm. Độ lệch đáp án của Qdrant có thể do cách xử lý điểm bằng nhau, chưa tìm hiểu.

## Chấm nhiều vector (MaxSim), 32 vector/bản ghi, câu hỏi 32 vector

| Hệ | 10.000: ms | trùng đáp án | 100.000: ms | trùng đáp án | Nạp 100.000 |
|---|---:|---:|---:|---:|---:|
| synGraph card (quét hết) | **2,8** | 100% | **20,4** | 100% | 7 s |
| synGraph CPU (quét hết) | 90 | 100% | 844 | 100% | 6 s |
| Qdrant chính xác | 17 | 100% | 257 | 100% | 410 s |
| Qdrant HNSW | 12,5 | 100% | 23,4 | 93,2% | 410 s |
| Milvus HNSW ef=64 | 81 | 99,6% | 88 | 99,4% | 1591 s |
| Milvus HNSW ef=256 | 82 | 99,8% | 73 | 99,8% | 1591 s |

- synGraph không dựng chỉ mục nên nạp nhanh; đổi lại thời gian tăng theo số vector, và vector phải vừa card.
- Trên CPU synGraph **chậm hơn Qdrant khoảng 3–5 lần**.
- Nạp của Qdrant/Milvus gồm chờ dựng chỉ mục; Milvus chèn lô 200 bản ghi qua gRPC, chưa thử nạp khối.

## Chia nhóm đồ thị (Louvain/Leiden)
Đồ thị cài sẵn nhóm 50 nút. Thời gian gồm dựng cấu trúc đồ thị trong bộ nhớ + chạy thuật toán; không gồm nạp dữ liệu vào Neo4j.

| Hệ | 100.000 nút (864 nghìn cạnh) | 1 triệu nút (8,6 triệu cạnh) | Modularity |
|---|---:|---:|---:|
| synGraph card, lượt 2 (cả vòng lặp trên card) | **0,43 s** | **5,3 s** | 0,909 / 0,910 |
| synGraph card, lượt 1 | 1,8–2,1 s | 8,7–11,7 s | 0,909 / 0,910 |
| synGraph CPU | 8,3–9,7 s | 97–116 s | như card |
| igraph Louvain (1 luồng) | 1,8–2,8 s | 24–34 s | như trên |
| igraph Leiden (1 luồng) | 1,5–1,9 s | 13–18 s | như trên |
| igraph, lượt 2 (Louvain / Leiden) | 1,46 / 1,04 s | 24,5 / 14,1 s | 0,909 / 0,910 |
| Neo4j GDS Louvain (tối đa 4 luồng) | 3,2–3,9 s | **9,0–14,3 s** | như trên |
| NetworkX | 27,7 s | không đo | như trên |

- Lượt 2: synGraph đo bằng `bench/ai_ops_bench.py community` (tải máy 43%), igraph chạy ngay sau trong cùng buổi bằng môi trường Python của dự án đo (tải 28%); thời gian igraph gồm dựng đồ thị từ danh sách Python. Neo4j GDS **chưa đo lại** ở lượt 2: so với số lượt 1 của nó (9,0–14,3 s).
- Lượt 1: ở 1 triệu nút synGraph card nhanh hơn Neo4j GDS 1,03–1,23 lần; ở 100.000 nút igraph Leiden nhanh hơn synGraph một chút. Lượt 2 đảo lại: synGraph nhanh hơn igraph Leiden 2,4 lần (100.000) và 2,7 lần (1 triệu).
- Trước khi tăng tốc: 36,6 s. Mã cũ và mới chạy xen kẽ trong cùng tiến trình: 24–26 s → 8,4–9,9 s, nhãn nhóm và modularity giống hệt.

## Chưa đo
FAISS, PLAID, cuGraph, Lucene/Elasticsearch; Milvus bản GPU; dữ liệu thật; lọc theo thuộc tính. Nhiều người hỏi cùng lúc mới đo phía synGraph ([tail_latency.md](tail_latency.md)), chưa đo Milvus/Qdrant cùng điều kiện.
