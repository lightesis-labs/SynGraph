# Ba thao tác cho ứng dụng AI: tìm lai, chấm nhiều vector, chia nhóm

Nguồn thô: `results/ai_ops.json`. Mã: `syngraph/textindex.py`, `syngraph/hybrid.py`, `syngraph/parts.py`, `syngraph/community.py`, `bench/ai_ops_bench.py`. Kiểm thử: `tests/test_hybrid.py`, `tests/test_parts.py`, `tests/test_community.py`.

## Cách đo
- Chạy lại: `SYNBIT_PATH=<synbit> python bench/ai_ops_bench.py --out results/ai_ops.json`.
- Máy: i5-13600K, 48 GB RAM, RTX 4070 (driver 610.88), Windows 11, Python 3.14.5, NumPy 2.5.5 (số luồng BLAS để mặc định). Đo ngày 2026-12-15. Máy dùng chung (tải 9–57% khi đo) nên số lệch vài chục phần trăm, riêng phần card ở một câu hỏi có lúc lệch gấp đôi. Mã đo tự tắt cơ chế Windows hạ tốc tiến trình chạy nền (EcoQoS).
- Dữ liệu nhân tạo, hạt giống 7. Mỗi số là số giữa của các lần lặp sau một lần chạy nóng (chia nhóm ở 1 triệu nút chỉ đo 1 lần).

## Chấm nhiều vector mỗi bản ghi (MaxSim)
Mỗi bản ghi 32 vector 128 chiều, câu hỏi 32 vector, lấy 10 bản ghi đầu.

| Bản ghi | Vector | Dung lượng | CPU | Card | Lần hỏi đầu trên card |
|---:|---:|---:|---:|---:|---:|
| 10.000 | 320.000 | 0,16 GB | 63 ms | 1,9 ms | 0,4 s |
| 100.000 | 3.200.000 | 1,64 GB | 0,72 s | 21 ms | 3,3 s |

Card và CPU ra cùng 10 bản ghi, điểm lệch dưới 1,5e-6. "Lần hỏi đầu" gồm chép vector lên card và biên dịch kernel; `warm()` (máy chủ tự gọi lúc khởi động) làm sẵn việc này.

Khi chỉ chấm một phần nhỏ (ít hơn 1/64 số vector, ví dụ lọc theo thuộc tính), kho gom riêng phần đó và tính trên CPU.

## Chia nhóm đồ thị (Louvain song song)
Đồ thị cài sẵn nhóm 50 nút, mỗi nút 8 cạnh trong nhóm, thêm 10% cạnh ngẫu nhiên.

| Số nút | Số cạnh | CPU (NumPy) | Card | Số nhóm | Modularity | Modularity của nhóm cài sẵn |
|---:|---:|---:|---:|---:|---:|---:|
| 10.000 | 86.367 | 0,34 s | **0,05 s** | 196 | 0,9028 | 0,9028 |
| 100.000 | 864.038 | 5,6 s | **0,43 s** | 536 | 0,9091 | 0,9070 |
| 1.000.000 | 8.640.175 | 76 s | **5,3 s** | 1.647 | 0,9103 | 0,9074 |

Số mới đo sau khi đưa cả vòng lặp lên card (tải máy 43%). Trước đó card là 0,11 s / 1,9–2,2 s / 9,9–11,5 s.

CPU và card cho **nhãn giống hệt nhau**. Số nhóm ít hơn số nhóm cài sẵn (200, 2.000, 20.000) là giới hạn đã biết của modularity (đồ thị càng lớn càng gộp nhóm nhỏ); muốn nhóm nhỏ hơn thì tăng `resolution`.

Đồ thị nhỏ (tính cạnh cả hai chiều): 3.400 cạnh CPU 5 ms / card 16 ms; 8.700: 14 / 19; 17.000: 22 / 19; 52.000: 92 / 46. Vì vậy từ 20.000 cạnh mới tự dùng card.

Bản trước (khoảng 9 s ở 1 triệu nút) mỗi vòng đều chép dữ liệu qua lại giữa card và máy chủ. Bản mới giữ cả vòng lặp trên card:
- Mỗi cạnh một luồng: một kernel cộng trọng số cạnh vào nhóm láng giềng (WIDE), một kernel tính điểm lợi khi chuyển nhóm (RATE), một kernel chọn nhóm tốt nhất cho mỗi nút (CHOOSE). Thông tin mỗi nút (bậc, tổng trọng số nhóm, còn đổi hay không) nằm trong một mảng 3n số trên card.
- Máy chủ chỉ đọc về một số nhỏ (số nút vừa đổi nhóm) để biết lúc dừng.
- Thứ tự cộng giữ cố định nên nhãn vẫn giống hệt bản CPU.

Đã thử và bỏ: một kernel mỗi nút tự duyệt láng giềng (MOVE). Ở các tầng sau, khi còn ít nút mà mỗi nút nhiều láng giềng, mỗi luồng phải làm việc O(bậc²) trong khi phần lớn card ngồi không, nên chậm hơn hẳn cách mỗi cạnh một luồng.

Nút có tổng trọng số từ 2^31 hoặc từ 4 triệu láng giềng trở lên thì cả tầng đó tính bằng CPU (kernel dùng số 32 bit).

## Tìm lai (nghĩa + từ khóa + bớt trùng ý)
Vector 128 chiều trên card, văn bản 30 từ (50.000 từ, phân bố Zipf), câu hỏi 4 từ, lấy 10 kết quả.

| Bản ghi | Chỉ nghĩa | Chỉ từ khóa | Cả hai | Cả hai + bớt trùng | Từ khóa, lọc còn một nửa | Lập chỉ mục văn bản |
|---:|---:|---:|---:|---:|---:|---:|
| 10.000 | 1,2 ms | 0,3 ms | 1,4–2,1 ms | 1,5–2,3 ms | 1,1–1,4 ms | 0,2–0,4 s |
| 100.000 | 6–10 ms | 2,5–4,3 ms | 7–12 ms | 6–11 ms | 13–14 ms | 2,3–3 s |

Bảng này hỏi lặp một câu với vector ngẫu nhiên không có cụm, đo lúc máy bận, nên cao hơn số 3,7–4,8 ms ở [compare_ai_ops.md](compare_ai_ops.md) (100 câu khác nhau). File thô giữ một lượt.

Phần từ khóa (BM25) chạy trên CPU. Đã làm để nhanh hơn (kết quả giống từng bit): cộng điểm thẳng vào mảng theo bản ghi thay cho sắp xếp; từ 20.000 văn bản, phần từ khóa chạy ở luồng phụ cùng lúc với phần vector.

## Nhiều người hỏi cùng lúc: trả lời cả nhóm trong một lượt
`hybrid_search_many` (tìm lai) và `search_parts_many` (MaxSim) nhận nhiều câu hỏi một lần. Máy chủ tự gom các câu `/search/hybrid` và `/search/parts` đang chờ có cùng tùy chọn và bộ lọc thành một nhóm. Kết quả từng câu **giống hệt từng bit** khi hỏi riêng; một câu lỗi chỉ trả lỗi về đúng người gửi.

64 câu hỏi khác nhau (1 vector 128 chiều + 4 từ; bản "+ MaxSim" thêm 8 vector phụ, mỗi bản ghi 8 vector phụ). Tải máy khoảng 35%. Số là tổng thời gian cho 64 câu.

| Bản ghi | Máy | Tìm lai: từng câu → cả nhóm | Tìm lai + MaxSim | Chỉ MaxSim |
|---:|---|---:|---:|---:|
| 10.000 | CPU | 26 → 18 ms (1,4×) | 357 → 247 ms (1,4×) | 265 → 213 ms (1,2×) |
| 10.000 | card | 91 → **14 ms (6,5×)** | 126 → **24 ms (5,3×)** | 20 → 11 ms (1,8×) |
| 100.000 | CPU | 339 → 226 ms (1,5×) | 3.331 → 3.092 ms (1,1×) | 3.448 → 2.920 ms (1,2×) |
| 100.000 | card | 216 → **89 ms (2,4×)** | 336 → **167 ms (2,0×)** | 117 → 82 ms (1,4×) |

Lần đo đầu, tìm lai trên card ở 100.000 chỉ được 808 → 716 ms. Đo từng phần thấy 1,16 s trên 1,39 s nằm ở bước gộp danh sách bản ghi của các từ (`np.unique` trên danh sách dài). Đã đổi: khi tổng độ dài các danh sách lớn hơn 1/8 số văn bản thì lấy thẳng các bản ghi có điểm khác 0 (`np.flatnonzero`). Điều này đúng vì mỗi từ khớp luôn cộng một số dương vào điểm, nên tập bản ghi và thứ tự tăng dần không đổi.

Chạy lại: `SYNBIT_PATH=<synbit> python bench/ai_ops_bench.py batch --out results/ai_ops.json` (chỉ ghi đè mục `batch`).

## Giới hạn
- So với Milvus, Qdrant, Neo4j GDS, igraph: xem [compare_ai_ops.md](compare_ai_ops.md); chưa so với FAISS, PLAID, cuGraph, Lucene. Cột "CPU" là bản chuẩn viết bằng NumPy của chính synGraph, chia nhóm chỉ chạy một luồng; không phải bản CPU tối ưu nhất có thể.
- Chấm nhiều vector quét toàn bộ, chưa có chỉ mục gần đúng. Vector phụ không vừa card thì chuyển từng khối (đúng nhưng chậm, xem [stream.md](stream.md)). Với tìm theo một vector, trường không vừa card đã có bản nén int8 nằm sẵn trên card, kết quả vẫn giống hệt (xem [card_codes.md](card_codes.md)).
- Chia nhóm dùng cạnh trong bảng K láng giềng và liên kết, nên kết quả phụ thuộc K và ngưỡng. Chưa đo trên đồ thị thật có nút bậc rất cao (nút trên 512 cạnh được tính trên CPU).
- Chỉ mục từ khóa nằm trong RAM, dựng lại mỗi lần mở kho. Tách từ không theo từ điển của ngôn ngữ nào; chữ Hán, Nhật, Thái được cắt cặp ký tự.
