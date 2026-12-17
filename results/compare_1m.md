# So với Neo4j và Milvus ở 1 triệu vector thật, cùng qua mạng (2026-12-15 đến 17)

## Kết luận ngắn

Với sáu tiến trình đọc CPU, synGraph vượt số đo Neo4j ở cả đi liên kết 2 bước và tìm đường ngắn nhất trên đồ thị một triệu nút với 16 hoặc 64 người hỏi. Kết quả đọc đồ thị mới nhất nằm ở [mục 10](#10-đọc-đồ-thị-khi-nhiều-người-hỏi), dùng số Neo4j từ lượt trước. Tìm gần đúng khi nhiều người hỏi và ghi lẻ có số đo riêng ở bảng dưới. Chưa đo hiệu năng khi tải đọc đồ thị xen kẽ với ghi.

| Việc | Kết quả |
|---|---|
| Đi theo liên kết 2 bước, một người hỏi | **Thắng**: 0,35 ms; Milvus 3,0; Neo4j 3,4 (gần 10 lần) |
| Tìm vector **đúng 100%** | **Ngang** Milvus quét hết trên card khi một người hỏi (9,5 và 9,6 ms); **hơn** ở 16 người (763 và 245 câu/giây) và ở 64 người (1.144 và 934), nhờ kernel tính điểm mới (trước: 602 và 801) |
| Đi theo liên kết 2 bước, 64 người | **20.933–21.649 lượt/giây** với sáu tiến trình đọc, so với 4.480 của Neo4j (gấp 4,7–4,8 lần) |
| Tìm gần đúng (đúng 92–99%), một người hỏi | **Ngang** Milvus CAGRA (sau sửa lần 3, 2026-12-16): 4,26 ms ở đúng 99,15% (trước: 8,77 ms); Milvus CAGRA 3,4–3,9 ms ở 99%. Mức 95,5%: 2,65 ms. Nhiều người hỏi cùng lúc chưa đo lại qua mạng (số cũ 801 so với 3.059–3.992 câu/giây là trước sửa) |
| Tìm có lọc còn 1% bản ghi | **Thắng về độ trễ** (sau sửa): 2,4 ms, đúng 100%; Milvus 4,0–5,6; Neo4j 6,9–8,5 (trước sửa: 11,7). Khi 64 người: 1.665 câu/giây, hơn HNSW (1.202) và Neo4j (1.443), kém Milvus quét hết trên card (3.045) |
| Đường ngắn nhất | Một người hỏi: **0,51 ms** so với Neo4j 0,84 ms (synGraph trước sửa: 7,6 ms). Với 64 người và sáu tiến trình đọc: **16.890–18.109 lượt/giây** so với 11.518 của Neo4j (gấp 1,5–1,6 lần) |
| Ghi từng bản ghi | **Thua**: 11–24 ms; Milvus khoảng 2; Neo4j 4–8 (nhưng chỉ synGraph tính lại liên kết khi ghi). Nguyên nhân: mỗi lần ghi quét hết 3 GB vector (≈ 9 ms). Sửa lần 3: nhiều ghi đồng thời nay chia nhau lần quét (mỗi 16 bản ghi một lần): 23,0 → 6,0 ms mỗi bản ghi (gần 4 lần), kết quả giống từng bit ghi lần lượt (trừ cờ gợi ý `cut`, xem mục ghi) |

Nếu đặt yêu cầu đúng khoảng 99%, synGraph (đúng 100%, 1.144 câu/giây) hơn Neo4j mức 200 (795) và Milvus
HNSW trên CPU mức 256 (261), nhưng synGraph dùng card còn hai hệ kia dùng CPU. Trên cùng card, Milvus CAGRA
đúng 99,4% vẫn nhanh gấp gần 3 lần (3.059).

## Cách đo lượt 2026-12-15/16

Lượt đọc đồ thị ngày 2026-12-17 có cách chạy riêng ở [mục 10](#10-đọc-đồ-thị-khi-nhiều-người-hỏi).

- **Dữ liệu:** 1.000.000 vector Cohere thật × 768 chiều (bộ đề chuẩn VectorDBBench dùng), 1.000 câu hỏi và đáp án đã công bố.
- **Liên kết:** cả ba hệ dùng **cùng một danh sách** 15.279.516 cạnh (tối đa 16 láng giềng, giống ≥ 0,8), do synGraph dựng kiểu gần đúng (giữ khoảng 83% cạnh thật). Neo4j nạp thành cạnh `SIM`; Milvus nạp thành trường mảng.
- **Đáp án độc lập:** tìm vector theo đáp án công bố; tìm có lọc (9.887 bản ghi khớp) bằng NumPy quét hết; đi 2 bước bằng `oracle.py`; đường ngắn nhất (200 cặp, 1–5 bước) bằng phép tìm theo chiều rộng viết riêng.
- **Điều kiện chung:** cùng máy, cả ba đều qua mạng nội bộ (Milvus, Neo4j bằng thư viện chính thức; synGraph bằng HTTP thường), mỗi lúc chỉ một hệ chạy, khởi động trước 4 giây, 300 câu hỏi lần lượt, rồi 1/16/64 người gọi liên tục trong 8 giây từ 8 tiến trình.
- **Phiên bản:** Milvus 2.6.22 (bản CPU và bản card), Neo4j 2026.11 Community, pymilvus 2.6.18, thư viện neo4j 6.4.1. synGraph là bản đang phát triển, chưa commit.
- **Máy:** i5-13600K, RTX 4070 12 GB (driver 610.88), Windows 11, Python 3.14. Lúc rảnh trước khi đo, CPU bận 3–13%, card 0–4%.
- **Chỉ mục:** HNSW M=30, efConstruction=360 cho cả Milvus và Neo4j; CAGRA 64/32. "Mức" là độ kỹ khi tìm (càng cao càng đúng, càng chậm).

## Tìm vector (10 kết quả)

| Hệ | Mức | Đúng | p50 ms | p95 ms | câu/giây: 1 người | 16 | 64 |
|---|---|---|---|---|---|---|---|
| synGraph (card) | quét hết | **1,0** | 9,50 | 10,3 | 106 | 763 | 1.144 |
| synGraph (CPU) | quét hết | **1,0** | 127 | 134 | 8 | 10 | 16 |
| Milvus (card) | quét hết | **1,0** | 9,59 | 10,6 | 106 | 245 | 934 |
| Milvus HNSW (CPU) | 32 | 0,958 | 3,42 | 4,98 | 343 | 1.012 | 1.162 |
| | 100 | 0,987 | 4,34 | 5,60 | 226 | 485 | 512 |
| | 256 | 0,995 | 6,97 | 8,44 | 143 | 238 | 261 |
| Milvus CAGRA (card) | 32 | 0,923 | 3,92 | 5,44 | 189 | 1.322 | 3.992 |
| | 128 | 0,990 | 3,41 | 4,59 | 201 | 1.355 | 3.679 |
| | 256 | 0,994 | 3,78 | 5,47 | 261 | 1.281 | 3.059 |
| Neo4j (CPU) | 10 | 0,926 | 11,1 | 15,2 | 140 | 1.518 | 1.902 |
| | 50 | 0,979 | 11,4 | 15,2 | 105 | 1.178 | 1.324 |
| | 200 | 0,990 | 17,1 | 20,3 | 67 | 782 | 795 |

Neo4j nén vector còn 1 bit rồi chấm lại gấp 3 số ứng viên: đó là mặc định của nó, không phải tôi chọn.

## Tìm vector rồi đi 2 bước

| Hệ | Mức | Đúng | p50 ms | lượt/giây: 1 người | 16 | 64 |
|---|---|---|---|---|---|---|
| synGraph (card) | quét hết | **1,0** | 10,0 | 100 | 440 | 634 |
| synGraph (CPU) | quét hết | **1,0** | 127 | 8 | 8 | 8 |
| Milvus (card) | quét hết | **1,0** | 12,3 | 85 | 207 | 611 |
| Milvus HNSW (CPU) | 32 / 100 / 256 | 0,955 / 0,985 / 0,994 | 5,4 / 7,1 / 9,5 | 197 / 150 / 109 | 767 / 425 / 214 | 893 / 465 / 240 |
| Milvus CAGRA (card) | 32 / 128 / 256 | 0,919 / 0,988 / 0,992 | 10,1 / 8,0 / 6,5 | 146 / 100 / 105 | 866 / 897 / 851 | 1.899 / 1.870 / 1.700 |
| Neo4j (CPU) | 10 / 50 / 200 | 0,927 / 0,978 / 0,988 | 9,3 / 10,1 / 14,9 | 137 / 101 / 66 | 1.469 / 1.102 / 691 | 1.600 / 1.166 / 748 |

Đây là câu hỏi "đúng nghề" của synGraph nhưng lợi thế đi liên kết bị bước tìm vector che mất: tìm chiếm hơn 9 trong 10 ms.

## Tìm có lọc (còn ~1% bản ghi)

| Hệ | Đúng | p50 ms | câu/giây: 1 người | 16 | 64 |
|---|---|---|---|---|---|
| synGraph (card), mặc định, **sau sửa** | 1,0 | **2,43** | 404 | 1.588 | 1.665 |
| synGraph (card), mặc định, trước sửa | 1,0 | 11,7 | 90 | 506 | 752 |
| synGraph (card), `selective` (nay chậm hơn mặc định) | 1,0 | 10,2 | 99 | 107 | 110 |
| synGraph (CPU), mặc định | 1,0 | 126 | 8 | 10 | 16 |
| synGraph (CPU), `selective` | 1,0 | 12,8 | 80 | 84 | 86 |
| Milvus (card), quét hết | 1,0 | 4,0 | 208 | 1.046 | 3.045 |
| Milvus HNSW (CPU) | 1,0 | 4,7–5,1 | 217 | 818 | 1.202 |
| Milvus CAGRA (card) | 0,996–1,0 | 4,7–5,6 | 177 | 353 | 402 |
| Neo4j (CPU) | 0,97–1,0 | 6,9–8,5 | 143 | 1.467 | 1.443 |

Cột câu/giây của Milvus HNSW, CAGRA và Neo4j đo ở mức kỹ nhất.

**Cách sửa:** khi bộ lọc chỉ còn tối đa 1/8 số bản ghi, card chỉ chấm đúng các bản ghi khớp (nhân mới "gom rồi chấm"),
cộng phép cộng giữ nguyên thứ tự như quét hết nên kết quả **giống hệt từng bit**. Danh sách "bản ghi nào khớp" được nhớ
lại cho tới khi thuộc tính đổi. Số đo trong tiến trình: 11,03 → 1,49 ms; phần tính danh sách khớp 2,04 → 0,001 ms.

## Đi 2 bước theo liên kết (mọi hệ trả lời giống hệt đáp án)

Bảng này lưu lượt đo 2026-12-15/16 với synGraph chạy một tiến trình. Xem [kết quả chia tải đọc](#10-đọc-đồ-thị-khi-nhiều-người-hỏi) cho 16 và 64 người hỏi.

| Hệ | p50 ms | p95 ms | lượt/giây: 1 người | 16 | 64 |
|---|---|---|---|---|---|
| synGraph (card) | **0,35** | 0,58 | **3.018** | 3.505 | 3.462 |
| synGraph (CPU) | **0,29** | 0,45 | **3.014** | 3.634 | 3.523 |
| Milvus (3 cấu hình) | 3,0–3,1 | 4,4–4,5 | 268–314 | 2.199–2.222 | 2.622–2.839 |
| Neo4j | 3,43 | 6,79 | 639 | **5.138** | **4.480** |

Một lượt gọi rỗng đã tốn 0,2 ms (synGraph), 0,7–0,8 (Milvus), 0,9 (Neo4j). Trừ đi thì synGraph vẫn nhanh hơn nhiều,
nhưng một phần lợi thế là do đường truyền gọn hơn, không phải do thuật toán.

## Đường ngắn nhất (mọi hệ đúng 100%; Milvus không có phép này)

Bảng này lưu lượt đo 2026-12-15/16 với synGraph chạy một tiến trình. Xem [kết quả chia tải đọc](#10-đọc-đồ-thị-khi-nhiều-người-hỏi) cho 16 và 64 người hỏi.

| Hệ | p50 ms | p95 ms | lượt/giây: 1 người | 16 | 64 |
|---|---|---|---|---|---|
| synGraph (card), **sau sửa (tìm từ hai đầu)** | **0,51** | 0,83 | 1.839 | 2.143 | 2.052 |
| synGraph (card), sau sửa lần 1 (một đầu) | 1,71 | 2,87 | 457 | 528 | 522 |
| synGraph (card), trước sửa | 7,61 | 9,48 | 129 | 141 | 146 |
| synGraph (CPU) | 1,79 | 3,20 | 504 | 573 | 597 |
| Neo4j | **0,84** | 1,30 | **808** | **9.852** | **11.518** |

**Cách sửa:** chạy phép tìm theo chiều rộng bằng CPU trước; chỉ khi một bước sắp mở hơn 1/16 số cạnh thì chuyển phần
còn lại cho card (khoảng cách là duy nhất nên kết quả giống hệt). Trên 12 cặp xa nhau của 1 triệu nút: chỉ CPU
36–243 ms, chỉ card 32–107 ms, kết hợp 13–30 ms. Lần sửa thứ hai (2026-12-16): tìm theo chiều rộng **từ hai đầu**
(mỗi lần mở phía có biên nhỏ hơn) cùng bảng đánh dấu riêng mỗi luồng và bỏ phép quét lại để lấy "dấu" của đồ thị
(0,48 → 0,026 ms): trong tiến trình 1,47 → 0,32 ms, qua mạng 1,71 → 0,51 ms, đúng 100% trên 200 cặp. Ở lượt đó, một tiến trình bị nghẽn khi đông người. Kết quả sau khi chia tải nằm ở [mục 10](#10-đọc-đồ-thị-khi-nhiều-người-hỏi).

## Ghi từng bản ghi (p50, ms; 30 lần mỗi loại; mọi hệ thấy ngay dữ liệu mới)

| Hệ | Sửa | Thêm lần đầu | Thêm | Xóa |
|---|---|---|---|---|
| synGraph (card) | 24,5 | 13,9 | 11,2 | 12,0 |
| synGraph (CPU) | 347 | 123 | 126 | 218 |
| Milvus (3 cấu hình) | 2,2–2,8 | 2,0–2,8 | 2,1–2,3 | 1,7–1,8 |
| Neo4j | 7,9 | 29,3 | 6,5 | 3,9 |

**Vì sao 10–25 ms (`writes_why.json`, trong tiến trình, trên bản sao kho):** nhật ký + ép đĩa chỉ 0,3 ms; kho không nhật ký 9,7 (thêm) / 10,7 (xóa) / 24,1 ms (sửa). Một lần thêm quét hết 3 GB vector để tìm láng giềng của bản ghi mới: đó là một lần đọc bộ nhớ card ≈ 9 ms (cùng giá một lần tìm quét hết). Sửa tốn hai lần quét: một để lấp lại danh sách của những người từng giữ bản ghi cũ, một để nối bản ghi mới. Theo lô thì chia nhau một lần quét: lô 4 → 6,5 ms, 16 → 2,3, 64 → 1,5 ms mỗi bản ghi (`upsert_many`). Máy chủ gom ghi đồng thời bằng `upsert_group`; sau sửa lần 3 (mục 5) trên card nó cũng chia nhau lần quét theo nhóm ≤ 16 (nhật ký vẫn ghi từng thao tác nên chạy lại giống từng bit): 23,0 → 6,0 ms mỗi bản ghi ở nhóm 16. Một ghi đơn lẻ vẫn ≈ 12,7 ms.

**Không cùng khối lượng việc:** synGraph tính lại liên kết giống nhau cho bản ghi mới và các láng giềng. Milvus và Neo4j
chỉ lưu vector; liên kết của chúng cũ đi cho tới khi ứng dụng tự tính lại. Mức bảo đảm ghi xuống đĩa khi mất điện
của ba hệ cũng chưa được làm cho bằng nhau.

## Nạp và bộ nhớ

| Hệ | Nạp 1 triệu (giây) | Mở lại (giây) | RAM sau nạp → cuối (MB) |
|---|---|---|---|
| synGraph (card) | 1.237, **gồm cả tính liên kết** (lần đo trước: 877) | 18,4 | 4.554 → 5.117 |
| synGraph (CPU) | như trên | 7,0 | 3.694 → 4.134 |
| Milvus HNSW | 106 + 1.634 chỉ mục + 10 | chưa đo | 5.010 → 4.996 |
| Milvus CAGRA | 108 + 133 + 9 | chưa đo | 2.142 → 2.431 |
| Milvus quét hết | 109 + 96 + 15 | chưa đo | 1.763 → 1.983 |
| Neo4j | 132 + 298 cạnh + 338 chỉ mục | chưa đo | 4.822 → 6.095 |

Milvus và Neo4j được cho sẵn liên kết. Lần nạp của synGraph đo khi có bài thử nhỏ chạy cùng lúc nên có thể chậm hơn thực tế.

## Vì sao synGraph thua (đo bên trong, không qua mạng)

| Chỗ thua | Nguyên nhân đo được |
|---|---|
| Tìm có lọc (**đã sửa**) | Trước: chấm cả 1 triệu bản ghi (8,5 ms) rồi mới bỏ 99%; danh sách khớp tính lại mỗi câu (2,0 ms). Chế độ `selective` gom từ RAM bằng CPU, 10,9 ms. Nay: chấm riêng bản ghi khớp trên card và nhớ danh sách khớp. |
| Đường ngắn nhất (**đã giảm**) | Trước: bản card quét mọi nút ở mỗi bước, 7,4 trong 7,9 ms, trong khi đường CPU chỉ 1,65 ms. Nay mặc định bắt đầu bằng CPU rồi chuyển sang card khi bước quá rộng: 1,47 ms trong tiến trình. |
| Đông người | Máy chủ Python trả lời trên một luồng (GIL): 1 → 64 người chỉ tăng 2.851 → 3.254 lượt/giây (đi 2 bước) và 1.839 → 2.052 (đường ngắn nhất). Xem mục dưới. |
| Tìm gần đúng (**đã sửa**) | Trước: ứng viên nằm rải nên 96 cụm tốn 8,7 ms ≈ quét hết. Nay: bản sao xếp liền theo cụm trên card, 4,26 ms cùng độ đúng. Xem mục 4. |
| Ghi (**đã giảm**) | Mỗi lần ghi quét hết 3 GB vector (≈ 9 ms). Nay nhiều ghi đồng thời chia nhau một lần quét; xem mục ghi và mục 5. |

## Ba việc làm thêm ngày 2026-12-16 (kết quả đo trong tiến trình)

**1. Kernel tính điểm nhanh hơn 1,75 lần, vẫn giống từng bit.** Mỗi nhóm 16 câu (trước: 8) đọc ma trận 3 GB một lần. Lô 64 câu: 59,9 → 34,3 ms (1.068 → 1.869 câu/giây); lô 16: 15,8 → 9,5 ms; một câu lẻ không đổi (8,9 ms, bị băng thông chặn). Bảng quét ô: `H:\synGraph-compare\results\big_1000000\tiles.json`.

**2. Tìm gần đúng (chỉ mục cụm, 1000 cụm) chạy được trên card, nhưng không thắng quét hết ở mức 99%.** 200 câu, đúng so với đáp án công bố:

| Số cụm quét | Đúng (10 đầu) | Card (ms) | CPU cũ (ms) |
|---|---|---|---|
| 8 | 0,821 | 1,78 | 13,7 |
| 16 | 0,893 | 2,79 | 26,3 |
| 32 | 0,955 | 4,0 | 55,5 |
| 64 | 0,982 | 6,46 | 88,7 |
| 96 | 0,992 | 8,68 | 133,6 |

Quét hết trên card: đúng 1,0 ở 8–9,5 ms. Ở lần sửa này mức 99% tốn bằng quét hết, vì dòng ứng viên nằm rải trên bố cục chuyển vị nên đọc ~4 lần chậm hơn mỗi dòng so với quét liền. **Đã làm tiếp (mục 4 dưới đây):** bản sao xếp theo cụm trên card.

**3. Trần của một tiến trình máy chủ Python (2026-12-16).** Một yêu cầu rỗng đã tốn 0,08–0,105 ms nên máy chủ bão hòa ở khoảng 4–6 nghìn yêu cầu/giây; đi 2 bước 2,9–3,6 nghìn, đường ngắn nhất 2,0–2,4 nghìn. Chạy nhiều luồng trong một tiến trình: phép đi liên kết không tăng (GIL), đường ngắn nhất tăng 2,2 lần ở 8 luồng. Chỉnh `sys.setswitchinterval`: nhiễu, không đáng kể → không dùng. Đo từng đoạn (`compare/http_profile.py`, `http_loop_floor.py`): phần lớn thời gian một yêu cầu nằm ở thư viện HTTP chuẩn của Python (đọc dòng đầu, đọc đầu trang, ghi phản hồi), không phải ở phép đồ thị. Ước tính đổi sang vòng lặp bất đồng bộ chỉ thêm khoảng 25% cho phép đi liên kết; gộp ghi đầu trang với thân phản hồi được khoảng 5%. Cả hai không đổi được thứ hạng so với Neo4j (gấp 3–5 lần). Viết lại bằng Rust thì là việc lớn nên **không làm** khi chưa có người dùng đọc đông thật. Mục 7 ghi phép thử nhiều cổng. [Mục 10](#10-đọc-đồ-thị-khi-nhiều-người-hỏi) ghi kết quả sau khi chia tải ngay trên một cổng. Mã: `compare/big_threads.py`, `big_floor.py`, `http_profile.py`, `http_loop_floor.py`.

**4. Tìm gần đúng nhanh gấp 2 lần nhờ bản sao xếp theo cụm trên card.** Bản sao ma trận (cột-chính, như bản gốc) nhưng các dòng cùng cụm nằm liền nhau; một truy vấn đọc một khúc liền cho mỗi cụm thay vì nhặt từng dòng rải rác. Kết quả **giống từng bit** với cách nhặt rải (kiểm bằng `==` trong `tests/test_card_gather.py`, cả khi sửa/thêm/xóa dòng và khi dựng lại chỉ mục). Đo ở 1 triệu × 768, 1.000 cụm, 200 câu (`ann_auto.json`; `card` = bản xếp theo cụm, `rải` = cách nhặt rải cũ trên card, `CPU` = cách cũ):

| Số cụm quét | Đúng (10 đầu) | Card, xếp theo cụm (ms) | Card, nhặt rải (ms) | CPU (ms) |
|---|---|---|---|---|
| 8 | 0,8205 | 0,75 | 1,94 | 12,8 |
| 16 | 0,8925 | 1,49 | 2,57 | 24,6 |
| 32 | 0,955 | 2,65 | 4,33 | 48,4 |
| 48 | 0,973 | 2,26 | 4,76 | 72,4 |
| 64 | 0,982 | 2,70 | 5,96 | 93,9 |
| 96 | 0,9915 | **4,26** | 8,77 | 137,5 |

Quét hết trên card (đúng 100%) 8–9,5 ms, nên ở mức 99% nay gần gấp đôi quét hết; Milvus CAGRA 3,4–3,9 ms ở 99%. Đo riêng nhân ở 96 nghìn dòng: nhặt rải 4,06 ms, đọc liền 0,89–1,03 ms; cho mỗi luồng xử lý nhiều dòng làm nhặt rải **chậm hơn** (5,7 ms ở 4 dòng/luồng) nhưng đọc liền thì nhanh nhẹ (0,89 ở 4), nên nhân 4 dòng/luồng chỉ dùng cho đọc liền (`compare/exp_contig.py` → `ann_order.json`). **Cái giá:** thêm ≈ 3,07 GB card ở 1M × 768, dựng lười ở câu hỏi gần đúng đầu tiên (1–2 giây), chỉ dựng khi ≤ 60% bộ nhớ card còn trống, nếu không thì quay về cách nhặt rải (kết quả không đổi). Dòng thêm/sửa sau khi dựng chỉ mục luôn được chấm từ bản chính. Chưa đo qua mạng và nhiều người hỏi cùng lúc.

**5. Nhiều ghi đồng thời chia nhau một lần quét.** Trên card, tổng điểm được cộng theo thứ tự cố định nên kết quả không phụ thuộc cỡ lô, nhờ vậy mỗi nhóm ≤ 16 bản ghi dùng chung một lần quét mà id và điểm liên kết **giống từng bit** ghi lần lượt (36 ca kiểm: 0 sai). Trên CPU không bảo đảm vậy (phép nhân ma trận làm tròn khác theo cỡ lô) nên chỉ bật khi chạy trên card và không có chỉ mục gần đúng cần cập nhật (`shares_scan()`). Đo ở 1M (`group_writes.json`, ms mỗi bản ghi; lần đầu 12,7):

| Số ghi cùng lúc | Từng cái | Chia nhau | Nhanh |
|---|---|---|---|
| 4 | 50,9 | 10,5 | 4,8× |
| 16 | 23,0 | 6,0 | 3,9× |
| 64 | 19,6 | 6,6 | 3,0× |

Cỡ nhóm chia sẻ tối đa 16 để người đọc không phải chờ quá lâu giữa các nhóm. **Khác biệt đã biết:** cờ `cut` trong bảng cạnh là gợi ý bảo thủ và có thể khác giữa ghi lô và ghi lần lượt (3 so với 4 trong 36 ca; lô ít cờ thừa hơn); id và điểm không khác. Mã: `compare/big_group.py`, `exp_batch_eq4.py`; kiểm thử `tests/test_group_card.py`.

**6. Chọn top-k ngay trên card cho tìm gần đúng, và một lỗi rò bộ nhớ đã sửa (2026-12-16).** Sau khi chấm điểm các dòng ứng viên, trước đây ta tải hết điểm về máy chủ rồi lọc/sắp ở đó. Nay, khi số ứng viên ≥ 32.768 (`cluster_top_rows`), card tự chọn top-k (xin dư: `k = min(giới hạn trên, limit + max(limit, 16))`) và chỉ trả k dòng. Chọn top trên card hòa điểm theo vị trí chứ không theo mã bản ghi, nên có kiểm chính xác: chấp nhận khi card trả ít hơn k dòng (tức đã lấy hết dòng ≥ ngưỡng) hoặc điểm thứ `limit` sau khi lọc lớn hơn **chặt** điểm nhỏ nhất card trả; còn lại quay về lọc ở máy chủ (`cluster_fallbacks` đếm số lần). Kết quả giống từng bit (200/200 câu mỗi mức; kiểm thử có 100 vector giống hệt, có xóa/sửa, và ép `cluster_top_rows = 0` để chắc chắn đường quay về chạy). Đo ở 1M × 768, xen kẽ 3 vòng × 200 câu, p50 ms (`ann_topk_ab.json`, lệnh `python -m compare.exp_topk_ab`):

| Số cụm quét | Chọn top trên card | Lọc ở máy chủ | Nhanh hơn |
|---|---|---|---|
| 8 | 2,17 | **1,25** | chậm 1,7× |
| 16 | 2,35 | **1,50** | chậm 1,6× |
| 24 | 2,84 | **2,25** | chậm 1,3× |
| 32 | **3,08** | 3,33 | 8% |
| 48 | **3,01** | 3,42 | 12% |
| 64 | **3,54** | 4,16 | 15% |
| 96 | **4,74** | 6,30 | 25% |

**Kết quả âm tính ghi lại:** lệnh chọn top có chi phí cố định ≈ 1 ms nên ở ít ứng viên (≤ 24 cụm ≈ ≤ 24 nghìn dòng) chậm hơn lọc ở máy chủ; điểm hòa vốn ≈ 32 nghìn ứng viên, nên ngưỡng mặc định là 32.768 (đã tự động, ở mức ≥ 32 cụm mới bật). Cải thiện cho mức 99%: ~6,3 → ~4,7 ms ở 96 cụm. Số trước đó "4,26 ms ở 96 cụm" (mục 4) đo lúc máy rảnh; lần đo mục 6 đo xen kẽ nên số so sánh được với nhau, không nên so tuyệt đối với mục 4. Lần chạy lại `compare.big_ann` lúc máy bận (nhiều phiên cùng dùng card/CPU) chậm hơn 1,5–1,8×; bản sạch giữ ở `ann_auto_before_topk.json`.

**Lỗi đã sửa (do chính lần sửa mục 4 gây ra):** bản sao xếp theo cụm trên card không được giải phóng khi xóa trường hoặc đóng mirror, vì hai hàm `forget`/`drop_mirrors` tôi viết bị hai hàm cùng tên định nghĩa ở dưới trong cùng lớp ghi đè (mã chết). Tái hiện bằng `test_ordered_copy_is_freed_with_the_field_and_the_mirrors` (trước khi sửa: thất bại, bản sao còn trong bộ nhớ), nay đã gộp vào hai hàm gốc và test qua.

**7. Thử đọc nhiều tiến trình ở 20 nghìn bản ghi (2026-12-16).** Thử vượt trần khoảng 3.000 lượt/giây của một tiến trình bằng cách dùng các máy dự phòng ở nhiều cổng, tính bằng CPU với 12 người gọi. Bảng tính theo lượt/giây (`results/big_20000/readers.json`, `farm.json`).

| Cách chạy | Đi liên kết | Đường ngắn nhất |
|---|---|---|
| 1 tiến trình | 2.833–3.392 | 1.881–1.919 |
| 2 tiến trình riêng lẻ | 5.863 | 3.872 |
| 4 tiến trình riêng lẻ | **12.169** (4,3×) | 6.182 (3,2×) |
| máy chính + 2 máy dự phòng (sao chép thật) | **10.047** (3,0×) | 4.587 (2,4×) |

Phép đi liên kết tăng gần theo số tiến trình. Máy dự phòng trong lượt thử này thấy ghi mới sau 0,18–0,23 giây (5 lần đo, `poll_seconds` 0,2) và từ chối ghi (409). Chia tải qua một cổng và số đo ở một triệu nút nằm ở [mục 10](#10-đọc-đồ-thị-khi-nhiều-người-hỏi). Mã thử ở 20 nghìn bản ghi gồm `compare/exp_readers.py` và `compare/exp_farm.py`.

**8. Đo ở 200 nghìn, 500 nghìn, 1 triệu (cùng bộ Cohere, cùng máy, `compare.big`, chỉ synGraph card; p50 ms; 64 người gọi cho lượt/giây).** Cột 10 triệu là ước tính từ ba điểm đo; số đo thật của riêng phép tìm đúng ở 10 triệu nằm ở mục 9 (và khác ước tính ở dòng 64 người).

| | 200 nghìn | 500 nghìn | 1 triệu | Ước tính 10 triệu |
|---|---|---|---|---|
| Quét hết (1 người) | 6,5 | 6,1 | 9,5 | ≈ 90 nếu vector vừa card (không vừa) |
| Quét hết, 64 người (lượt/giây) | 1.810 | 1.631 | 1.144 | ≈ 100 |
| Tìm có lọc còn 1% | 2,16 | 2,07 | 2,51 | cùng cách quét trên card: tăng theo số dòng khớp |
| Đi 2 bước | 0,37 | 0,58 | 0,32 | không đổi (phụ thuộc đồ thị, không phụ thuộc N) |
| Đường ngắn nhất | 0,53 | 0,66 | 0,51 | gần không đổi |
| Sửa một bản ghi | 11,8 | 15,1 | 24,5 | ≈ 200 (mỗi lần ghi quét hết) |
| Thêm / xóa | 4,0 / 4,4 | 7,3 / 7,8 | 11,2 / 12,0 | ≈ 100 |
| RAM tiến trình sau khi nạp (MB) | 1.044 | 2.357 | 4.565 | ≈ 45.000 |
| Mở lại kho + làm nóng (giây) | 4,6 | 11,0 | 18,7 | ≈ 200 |

Kết luận đọc từ bảng: đi liên kết và đường ngắn nhất **không tăng theo N** (phụ thuộc đồ thị, 16 cạnh mỗi nút); quét hết, ghi và RAM tăng gần tuyến tính theo N (RAM ≈ 4,5 KB mỗi bản ghi). Điểm 200 nghìn → 500 nghìn của quét hết (6,5 → 6,1 ms) nằm trong nhiễu vì dưới ≈ 1 triệu thời gian bị chặn bởi phí cố định chứ chưa bởi băng thông (3 GB / 9,5 ms ≈ 340 GB/s ở 1 triệu). **Ở 10 triệu cần chỉ mục gần đúng và/hoặc bản nén int8 trên card** (`card_codes.md`: 8 ms ở 1 triệu × 384 chiều). Nếu giữ cùng độ đúng 99%, phần dòng phải chạm ≈ 10% nên chi phí tìm gần đúng ước tính tăng ≈ 10 lần (≈ 40 ms); chưa đo. Tìm gần đúng ở 200 nghìn (447 cụm) và 500 nghìn (707 cụm), `ann_447.json`/`ann_707.json`: ở 96 cụm đúng 99,35% / 99,25%, card 2,0 ms / 3,7 ms; các điểm nhỏ (8–48 cụm) **nhiễu nặng** (ví dụ 500 nghìn: 8 cụm 3,7 ms mà 32 cụm 2,3 ms) vì lúc đó nhiều phiên khác dùng CPU/card; không dùng chúng để kết luận về xu hướng. Dựng liên kết khi nạp (`syngraph_load_s`: 299 s, 975 s, 1.237 s) không đo sạch (máy bận khác nhau giữa các lần) nên không ngoại suy.

## 9. Đo tìm đúng ở 10 triệu vector

Ngày 2026-12-16, đo tốc độ và tính đúng với 10 triệu vector × 768 chiều trên dữ liệu tổng hợp (vector đơn vị quanh 2.000 tâm, độ tán 0,35). Vector gốc float32 (28,6 GiB) nằm trên đĩa (`np.memmap`), card chỉ giữ bản nén int8 7,23 GiB. Mã ở `bench/scale_10m_bench.py`, số thô ở `results/scale_10m.json`. Chạy bằng `SYNBIT_PATH=H:/SynBit python bench/scale_10m_bench.py --rows 10000000`.

| Việc | Kết quả |
|---|---|
| Sinh và ghi tệp 30,7 GB | 262 giây |
| Lần tìm đầu (đọc hết tệp từ đĩa, nén, đưa lên card) | **345 giây** (≈ 89 MB/s hiệu dụng, bị đĩa/trang nhớ chặn) |
| 1 câu | **92,5 ms** (10,8 câu/giây) |
| Lô 8 câu | 616 ms (13,0 câu/giây) |
| Lô 64 câu | 4.888 ms (**13,1 câu/giây**) |
| Số bản ghi tính lại chính xác mỗi câu | 184–222; không có câu nào phải quay về cách cũ |
| Đối chiếu NumPy quét hết 8 câu | **cùng khóa, cùng thứ tự** |

Điều rút ra: (1) tìm đúng 100% ở 10 triệu **làm được trên máy 12 GB card / 47 GB RAM** và đúng từng khóa; một câu 92 ms khớp ước tính (≈ 90 ms). (2) **Số 64 người ≈ 100 câu/giây ở bảng mục 8 sai**: đo thật chỉ 13 câu/giây, vì thời gian tăng đúng tỉ lệ số câu (lô không giúp gì, khác với 1 triệu: 9,5 ms → 34 ms cho 64 câu). Nghĩa là mỗi câu tốn riêng ≈ 77 ms. **Nguyên nhân chưa đo (chưa profile từng đoạn):** nghi nhất là phần chọn top-k trên card cho từng câu (duyệt 10 triệu điểm chặn mỗi câu), vì đọc 7,2 GB bản nén ở ≈ 400 GB/s chỉ cỡ 18 ms. Hướng thử: profile `_bounds` so với `CardScores.top` ở 10 triệu, rồi chọn top-k theo ngưỡng chung cho cả lô. (3) Nạp lần đầu 345 giây là chi phí một lần; mở lại kho dùng lại bản nén chưa làm (bản nén không lưu xuống đĩa). (4) RAM tiến trình khoảng 8,5 GB lúc đo (vector gốc đọc qua trang nhớ của hệ điều hành, không chép).

## 10. Đọc đồ thị khi nhiều người hỏi

Ngày 2026-12-17, đo lại trên một triệu nút và 15.279.516 cạnh có hướng của bộ Cohere ở trên. Máy chủ chia kết nối trên cùng một cổng cho các tiến trình đọc CPU. Một bản sao còn chậm chuyển yêu cầu về tiến trình chính để người gọi đọc được dữ liệu sau lần ghi đã báo thành công. Mỗi tiến trình đọc trả lời ngay trên luồng nhận yêu cầu và vẫn chạy lần lượt các thao tác trên bản sao đó. Khi tìm đường, máy chủ dùng lại chỉ mục đồ thị cho tới khi đồ thị thay đổi, dùng lại mảng đánh dấu và chỉ lần theo các tầng cần để dựng lại đường đi. Thứ tự chọn đường khi bằng số bước vẫn theo nút đứng trước nhỏ nhất, lần ngược từ đích.

**Kết quả.** Mỗi ô là số câu mỗi giây / thời gian trả lời p95 tính bằng mili giây (95% câu xong trong thời gian đó). Số tiến trình đọc là số chạy thêm ngoài tiến trình chính.

| Cấu hình | Đi 2 bước, 16 người | Đi 2 bước, 64 người | Đường ngắn nhất, 16 người | Đường ngắn nhất, 64 người |
|---|---:|---:|---:|---:|
| Neo4j Community 2026.11.0, lượt đo trước | 5.138 / 4,39 | 4.480 / 20,49 | 9.852 / 2,26 | 11.518 / 8,47 |
| synGraph trước tối ưu, 2 tiến trình đọc | 8.542 / 3,42 | 8.894 / 14,61 | 3.856 / 7,15 | 3.301 / 31,04 |
| synGraph sau tối ưu, 4 tiến trình đọc | 17.391 / 1,55 | 15.902 / 7,92 | 12.390 / 2,16 | 11.666 / 7,18 |
| synGraph sau tối ưu, 6 tiến trình đọc | 20.001 / 1,25 | 21.649 / 5,90 | 18.957 / 1,43 | 18.109 / 4,50 |

Với 64 người, 6 tiến trình đọc xử lý số câu đi 2 bước gấp 4,8 lần và số câu tìm đường ngắn nhất gấp 1,57 lần so với lượt Neo4j đã lưu. Thời gian trả lời trung vị (p50) lần lượt là 2,61 và 3,49 ms, so với 14,06 và 5,29 ms của Neo4j. Lượt 4 tiến trình đọc đạt số câu tìm đường mỗi giây gần ngang Neo4j, với p95 thấp hơn. Cả hai lượt tối ưu không có yêu cầu lỗi trong phép đo.

Đo lại riêng ở 64 người với 6 tiến trình đọc đạt 20.933 câu đi 2 bước/giây (p95 6,29 ms) và 16.890 câu tìm đường/giây (p95 6,19 ms), tương ứng gấp 4,67 và 1,47 lần lượt Neo4j đã lưu. Tổng RAM cuối lượt là 5.003 MiB. Chênh lệch giữa hai lượt cho thấy cần giữ khoảng kết quả khi trích số.

**Phương pháp.** Intel Core i5-13600K (14 nhân, 20 luồng), Windows 11 Enterprise build 26300, Python 3.14.5, NumPy 2.5.5, `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`. Hạt giống 7, 1.000 nút bắt đầu cho phép đi, 200 cặp cho tìm đường có giới hạn 6 bước. Mỗi người giữ một kết nối qua mạng nội bộ, gửi xong một câu mới gửi câu tiếp theo. Bản tối ưu đo từng phép trong 6 giây với tối đa 4 tiến trình phát tải. Neo4j dùng Bolt, chạy trong Docker giới hạn 7 GB, dùng tối đa 8 tiến trình phát tải ở lượt đo trước. Các lượt đo khác thời điểm, chạy từng loại yêu cầu riêng và trên cùng một máy với phía gọi.

**Độ đúng.** Gọi lại qua máy chủ sau phép đo với 6 tiến trình đọc. Cả 1.000 câu đi 2 bước khớp tập khóa và trọng số với bản tham chiếu Python (sai số cho phép `1e-6`), cả 200 câu tìm đường khớp số bước với đáp án tìm theo chiều rộng. Kiểm thử đồ thị so cả dãy nút trên các đường bằng nhau, và kiểm thử máy chủ hỏi ngay sau khi thêm hoặc xóa nút.

**Bộ nhớ.** Mỗi tiến trình đọc giữ một bản sao trên đĩa. Trên Windows, sau khi kiểm tra mã CRC của các tệp lúc mở kho, tiến trình trả các trang nhớ đã đọc cho hệ điều hành. Câu hỏi đồ thị sau đó chủ yếu dùng bảng cạnh. Tổng RAM của cây tiến trình máy chủ ở cuối tải từ 9.453 MiB ở lượt cũ (2 tiến trình đọc) còn 3.734 MiB (4 tiến trình đọc) và 5.005 MiB (6 tiến trình đọc). Đây là số cuối lượt đo, còn lúc khởi động có thể cao hơn. Thời gian từ lúc mở máy chủ tới khi các tiến trình đọc sẵn sàng là 107,9 và 58,1 giây ở hai lượt tương ứng. Hai lần chạy có trạng thái bộ nhớ đệm đĩa và tải nền khác nhau, nên không dùng số này để so tốc độ khởi động.

Nguồn số thô gồm [Neo4j](../../synGraph-compare/results/big_1000000/neo4j.json), [2 tiến trình đọc trước tối ưu](../../synGraph-compare/results/big_1000000/floor_cpu_readers2.json), [4 tiến trình đọc sau tối ưu](../../synGraph-compare/results/big_1000000/floor_cpu_readers4_optimized.json), [6 tiến trình đọc sau tối ưu](../../synGraph-compare/results/big_1000000/floor_cpu_readers6_optimized.json) và [lượt đo lại ở 64 người](../../synGraph-compare/results/big_1000000/floor_cpu_readers6_optimized_rerun.json).

## Các giả định cần kiểm tra thêm

| Điều có thể làm khuyến nghị sai | Cách thử rẻ nhất |
|---|---|
| ~~Nhớ danh sách khớp chỉ bớt 2 ms; cần chấm riêng bản ghi khớp trên card~~ | Đã thử: nhân gom-rồi-chấm xuống 1,49 ms trong tiến trình, 2,43 ms qua mạng. Nhưng chỉ lợi khi lọc còn ≤ 1/8 (với 16 câu một lúc, trên 1/8 thì chậm hơn quét hết) |
| ~~Đường ngắn nhất còn chậm hơn Neo4j (1,7 và 0,84 ms)~~ | Tìm từ hai đầu đạt 0,51 ms trong lượt trước. Mục 10 đo thêm đường ngắn nhất khi nhiều người gọi |
| Recall tìm gần đúng gắn với một cách chia 1000 cụm và một bộ dữ liệu | Chạy lại `compare/big_ann.py` với số cụm khác hoặc bộ dữ liệu khác |
| Ngưỡng 1/8 (lọc) và 1/16 (đường ngắn nhất) chỉ đo trên một máy, một bộ dữ liệu | Chạy lại `compare/big_gather.py` và `compare/big_path.py` trên card khác |
| ~~Một câu nhanh hơn nhưng đông người vẫn kẹt ở khoảng 3.500 lượt/giây~~ | Đã xử lý bằng chia tải đọc qua nhiều tiến trình trên một cổng (mục 10) |
| Người dùng thật không lọc còn 1%, cũng không hỏi đường ngắn nhất | Đếm loại câu hỏi trong nhật ký ứng dụng thật trước khi làm |
| Dữ liệu lớn hơn 1 triệu thì quét hết thua hẳn | **Đã đo** 200 nghìn, 500 nghìn, 1 triệu (mục 8) và 10 triệu (mục 9): một câu 92 ms, nhưng đông người chỉ 13 câu/giây (ước tính cũ ≈ 100 là sai) |

## Giới hạn của phép đo

- Một máy, một bộ dữ liệu. Chỉ synGraph (card) được đo lại trọn vẹn sau các sửa 2026-12-16 (lần cuối `syngraph_cuda.json`, kết thúc 08:49; bản trước đó `syngraph_cuda_before_tiles_and_path.json`); các hệ khác giữ số lần đo đầu, nên so sánh có độ lệch thời điểm. Sai khác giữa hai lần đo synGraph cùng mã (tìm có lọc 64 người 1.665 và 1.546; đi 2 bước 0,35 và 0,32 ms) là cỡ ±10%.
- Chiều rộng 16 câu làm tròn lô lên bội số của 16; chưa đo chậm đi ở lô 1–8 (đều ~9 ms). Ngưỡng gom 1/8 và chuyển CPU→card 1/16 đo một máy.
- Đường ngắn nhất hai đầu quay về cách một đầu khi vượt ngân sách mở; mọi 200 cặp đo đều đúng nên chưa gặp trường hợp này ở 1M.
- Bản sao xếp theo cụm (mục 4) và ghi chia nhau lần quét (mục 5) mới đo trong tiến trình, chưa đo qua mạng với nhiều người; các hệ khác giữ số đo cũ. Ghi chia nhau chỉ có trên card.
- Nhân gom-rồi-chấm chỉ dùng khi xin ≤ 256 kết quả và vector nằm hết trên card; đường truyền từng đoạn (vector lớn hơn card) giữ nguyên.
- Neo4j và Milvus chạy trong máy ảo Linux của Docker, giới hạn 7 GB RAM (Neo4j 2 GB heap + 2 GB pagecache); synGraph chạy thẳng trên Windows. Điều này **có thể làm hai hệ kia chậm hơn** so với máy chủ riêng.
- Bên gọi nằm cùng máy nên tranh CPU; ảnh hưởng nặng nhất tới các hệ chạy CPU.
- Liên kết là bảng gần đúng của synGraph: công bằng về tốc độ, không nói gì về chất lượng liên kết.
- Chưa đo: nhiều máy, 10 triệu bản ghi **thật** (mục 9 đo dữ liệu tổng hợp, chỉ tìm đúng 100%; chưa đo ghi, đi liên kết, tìm gần đúng ở 10 triệu), hiệu năng khi vừa đọc vừa ghi và bản Neo4j trả tiền.

## Chạy lại

Trong `H:\synGraph-compare` (bước chuẩn bị chỉ cần một lần):

```
.venv\Scripts\python -m compare.big_data --data <thư mục có base.npy, queries.npy, published_neighbors.npy>
sh compare/big_all.sh 1000000 syngraph_cuda milvus_cagra milvus_flat_gpu neo4j milvus_hnsw syngraph_cpu
.venv\Scripts\python -m compare.big_report --count 1000000     # in các bảng
.venv\Scripts\python -m compare.big_why                        # đo bên trong synGraph
.venv\Scripts\python -m compare.big_gather                     # lọc: gom-rồi-chấm so với quét hết theo tỉ lệ
.venv\Scripts\python -m compare.big_path                       # đường ngắn nhất: CPU, card, kết hợp
.venv\Scripts\python -m compare.big_ann                        # tìm gần đúng trên card: recall và ms theo số cụm
.venv\Scripts\python -m compare.big_threads                    # nhiều luồng trong tiến trình
.venv\Scripts\python -m compare.big_floor                      # trần của máy chủ (yêu cầu rỗng)
.venv\Scripts\python -m compare.big_writes [--profile]         # chia nhỏ thời gian một lần ghi lẻ
.venv\Scripts\python -m compare.big_group                      # ghi đồng thời: từng cái so với chia nhau lần quét
.venv\Scripts\python -m compare.exp_batch_eq4                  # lô và lần lượt có cho cùng id/điểm không
.venv\Scripts\python -m compare.exp_contig                     # nhân đọc rải so với đọc liền
.venv\Scripts\python -m compare.http_profile                   # đo từng đoạn một yêu cầu HTTP (1 người)
```

Chạy lại phép đo ở mục 10 trong PowerShell. Bộ đo tạo một bản sao kho trong thư mục tạm riêng cho mỗi lượt.

```powershell
$env:SYNBIT_PATH = 'H:/SynBit'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
.venv\Scripts\python -m compare.big_floor --count 1000000 --compute cpu --readers 6 --caller-processes 4 --clients 1 16 64 --work walk path --seconds 6 --output results/big_1000000/floor_cpu_readers6_local.json
```

Số gốc: `H:\synGraph-compare\results\big_1000000\*.json`; lượt synGraph đầu tiên là `syngraph_cuda_run1.json`.
Lượt đầu tiên hỏng giữa chừng vì bộ đo không nối lại khi máy chủ đóng kết nối rảnh quá 30 giây (chủ ý của synGraph); đã sửa bộ đo rồi chạy lại trọn vẹn.
