# Lộ trình: đưa synGraph thành CSDL đồ thị-vector cho suy luận trên máy chủ biên (2026-12-13)

Tài liệu này trả lời câu hỏi: *có thể xây synGraph thành một CSDL vector hiệu năng cao, cạnh tranh Milvus/Qdrant, bền, dữ liệu lớn, tự cải tiến theo thời gian, chạy trên máy chủ AI tại biên, phục vụ ứng dụng đầu tiên, semantic matcher và xử lý vector theo lô không?*

Mọi con số ghi "đã đo" có nguồn trong `results/`. Con số ghi "suy ra" là ước tính, **chưa đo**.

## 1. Câu trả lời ngắn

- **Được, nhưng không nên làm "một Milvus nữa".** Đấu trực diện ở việc "tìm vector giống nhất" là thua: Milvus đã có GPU (CAGRA), Qdrant có lọc theo thuộc tính rất tốt, cả hai có cụm nhiều máy, bản sao, SDK, hệ sinh thái nhiều năm.
- **Chỗ có thể thắng rõ rệt:** loại câu hỏi *"tìm hạt giống bằng vector, rồi đi nhiều bước theo quan hệ mờ, có trạng thái thay đổi theo thời gian"* — đúng kiểu ứng dụng đầu tiên. Milvus/Qdrant không có khái niệm đi nhiều bước; CSDL đồ thị (Neo4j…) không hiểu quan hệ mờ giữa các vector. Đã đo: đi 2 bước trên 20.000 bản ghi, synGraph 0,12 ms so với Redis HNSW 29 ms, cùng kết quả (`results/redis.md`); so với quét sống kiểu ứng dụng đầu tiên 107–163 ms (`results/chain_edges.md`).
- **Định vị đề xuất:** *CSDL đồ thị-vector cho suy luận* (vector + quan hệ mờ tính sẵn + trạng thái kích hoạt theo thời gian), đủ tốt ở phần tìm vector thường, vượt trội ở phần đi nhiều bước và xử lý theo lô.

## 2. Hiện trạng thật (để không tự lừa mình)

| Việc | Hiện có | Cách Milvus/Qdrant | Khoảng cách |
|---|---|---|---|
| Đi nhiều bước theo quan hệ mờ | Có, < 1 ms | Không có | **Thắng** |
| Tìm vector (hạt giống) | Quét toàn bộ (chính xác) | Chỉ mục đồ thị/IVF, hàng tỷ vector | Thua khi > ~1 triệu |
| Dựng bảng cạnh | Chính xác, tăng theo bình phương: 100.000 bản ghi 200 s trên card (`results/gpu.md`) | Không cần | 1 triệu ≈ vài giờ nếu không đổi cách (suy ra) |
| Ghi 1 bản ghi | Quét toàn bộ: 9 ms card / 80 ms CPU ở 100.000 | Vài ms | 1 triệu ≈ 0,1–0,8 s/bản ghi (suy ra) |
| Bền | Nhật ký + bản chụp, đã thử giết tiến trình; mô phỏng mất điện, mã kiểm từng dòng vector, sao lưu khi đang chạy (2026-12-14) | Đã kiểm chứng lâu năm | Chưa rút điện thật |
| Lọc theo phạm vi/chủ sở hữu | Thuộc tính + `where` (2026-12-14), quét mặt nạ theo dòng | Lọc thuộc tính trong chỉ mục | Chưa có chỉ mục lọc cho dữ liệu lớn; chưa phải phân quyền |
| Nhiều máy, bản sao | Không | Có | Thiếu (chưa cần cho máy biên) |
| Ngôn ngữ lõi | Python + NumPy (~1.400 dòng) | Go/C++/Rust | Giới hạn khi nhiều kết nối cùng lúc |
| Trạng thái theo thời gian, va chạm luồng | Không (chỉ giữ đường mạnh nhất) | Không | Chưa ai có — **cơ hội** |

## 3. Nghĩ lại từ gốc: năm ý thiết kế riêng

Đây là phần "thuật toán riêng". Mỗi ý là **giả thuyết**, có cách kiểm chứng ở mục 6.

### 3.1. Ba tốc độ dữ liệu, ba cách lưu

Dữ liệu của ứng dụng đầu tiên thay đổi ở ba nhịp rất khác nhau. Gộp chung một kho là gốc của chậm và khó bền.

| Lớp | Thay đổi | Cách lưu |
|---|---|---|
| Vector | Ghi một lần, gần như không sửa | Tệp bất biến theo "đoạn" (segment), đọc thẳng từ đĩa vào bộ nhớ (mmap), bản nén int8 + bản đầy đủ |
| Cạnh (quan hệ mờ tính sẵn) | Thêm theo lô, sửa khi gộp đoạn | Bảng thưa (CSR) theo đoạn + phần bổ sung nhỏ |
| Trạng thái kích hoạt, va chạm, trọng số học được | Liên tục, mỗi lần suy luận | Trong RAM/VRAM, chụp định kỳ; mất vài giây gần nhất khi sập là chấp nhận được (cấu hình được) |

Lợi ích: phần nóng (trạng thái) không bao giờ làm bẩn phần lớn và quý (vector, cạnh). Ghi vector/cạnh được phép chậm như bạn chấp nhận; đọc luôn nhanh.

### 3.2. Ghi theo lô trên card, cạnh vẫn chính xác

Bạn chấp nhận ghi chậm hơn — đây là đòn bẩy lớn nhất. Thay vì mỗi bản ghi quét toàn bộ kho một lần, gom B bản ghi mới (ví dụ 256–4.096, hoặc chờ tối đa vài trăm ms) rồi quét **một lần cho cả lô** trên card: đó là một phép nhân ma trận, card rất giỏi. Đã đo: 512 câu hỏi trên 100.000 bản ghi mất 146 ms trên card (`results/gpu.md`), tức ~0,3 ms mỗi bản ghi so với 9 ms khi làm lẻ. Kèm theo: gộp nhiều lần ghi nhật ký vào một lần ép đĩa (group commit).

### 3.3. Lọc có bảo đảm thay cho "gần đúng không biết sai bao nhiêu"

Milvus/Qdrant trả kết quả gần đúng; không biết lần này sót gì. Ý riêng: mỗi tầng lọc nhanh (bản nén 1 bit → int8 → đầy đủ) đi kèm **cận sai số tính được**. Ví dụ nén int8 thì điểm sai không quá ε, nên giữ mọi ứng viên có điểm nén ≥ ngưỡng − ε, rồi tính lại chính xác: **không sót cạnh nào**. Đường int8 hiện tại đã cho "mất kết quả 0" (`results/scale.md`). Khi phải dùng cách gần đúng thật (đồ thị lớn), hệ thống tự lấy mẫu so với bản chính xác và báo tỷ lệ sót, thay vì im lặng.

### 3.4. Một đồ thị, hai việc

Bảng cạnh "K láng giềng giống nhất" chính là nguyên liệu của chỉ mục tìm vector dạng đồ thị (CAGRA của NVIDIA cũng bắt đầu từ bảng K láng giềng rồi tỉa bớt). Vậy thêm quan hệ "giống chính nó" (cùng trường) là có luôn chỉ mục tìm hạt giống cho dữ liệu lớn, không cần cấu trúc thứ hai. Chèn bản ghi mới cũng dùng đồ thị này để tìm láng giềng nhanh, rồi lượt gộp đoạn chạy nền trên card sửa lại cho chính xác.

### 3.5. Lớp trạng thái theo thời gian: va chạm luồng tư duy

- Mỗi nút giữ vài số nhỏ: năng lượng, chiều biến thiên (gradient), thời điểm kích hoạt cuối, số luồng đã chạm. **Suy giảm tính lười**: chỉ tính `năng lượng × e^(−λ·Δt)` khi đọc, không quét cả kho theo giờ.
- Nhiều luồng tư duy chạy **chung một lần gọi card** (mỗi luồng là một cột), lan truyền cùng lúc trên cùng đồ thị. Nút được nhiều luồng *độc lập* chạm tới thì có điểm va chạm cao.
- Trọng số học được lưu riêng thành lớp phủ: `trọng số dùng = độ giống × hệ số học`, hệ số có trần, có suy giảm, có phiên bản để quay lui. Chỉ củng cố khi có xác nhận từ ngoài (người dùng, kết quả kiểm chứng) để tránh tự củng cố kết luận sai.
- Đã đo phần lan truyền: 1 triệu nút / 20 triệu cạnh, 3 bước: 5 ms trên card, 530 ms CPU (`H:/SynBit/results/graph_fuzzy.md`). **Chưa đo** phần học và va chạm.

## 4. Kiến trúc đề xuất

```mermaid
flowchart TD
    A["Ứng dụng: ứng dụng đầu tiên, semantic matcher, lô"] --> B["Cổng truy vấn + lập kế hoạch"]
    B --> C["Tìm hạt giống: đồ thị + lọc có bảo đảm"]
    B --> D["Đi nhiều bước + va chạm luồng"]
    E["Ghi mới"] --> F["Nhật ký gộp lần ép đĩa"]
    F --> G["Tính cạnh theo lô trên card"]
    G --> H["Đoạn bất biến: vector + cạnh"]
    C --> H
    D --> H
    D --> I["Lớp trạng thái trong RAM/VRAM"]
    J["Gộp đoạn + sửa cạnh chạy nền"] --> H
    K["Tự chỉnh tham số + đo sót"] --> B
```

Nguyên tắc:
- **CPU phải tự chạy đủ**, card chỉ là đường tăng tốc (máy biên có thể không có card, hoặc card đang bận chạy mô hình ngôn ngữ). Card có "ngân sách VRAM" cấu hình được và nhường khi mô hình cần.
- **Đường chuẩn bằng Python giữ nguyên** làm mốc so sánh; phần nóng (máy chủ, ghi, đi nhiều bước) chuyển sang Rust để chịu nhiều kết nối cùng lúc.
- **Không viết lại cái đã chín**: dùng thư viện lưu khóa-giá trị có sẵn cho siêu dữ liệu nhỏ (thuộc tính, phạm vi); chỉ tự định dạng tệp cho vector và cạnh (đơn giản, bất biến, có mã kiểm tra).
- **AI không tự sửa lõi lưu trữ đang chạy.** "Cải tiến liên tục" = tự chỉnh tham số (K, ngưỡng, cỡ lô, độ rộng quét) và học trọng số cạnh, luôn qua chạy bóng (shadow) so với bản chính xác, có quay lui.

## 5. Các giai đoạn, mỗi giai đoạn có cửa chặn

**Cập nhật triển khai 2026-12-13:** theo yêu cầu làm ngay phần ghi theo lô, đã thêm `upsert_many` cho kho RAM/kho bền và `POST /records/batch`. Cạnh được tính theo khối qua CPU/GPU, nhật ký nhiều khung PUT cũ nhưng chỉ ép đĩa một lần. Đây **chỉ là một phần P1**: chưa có đoạn bất biến, lõi Rust, chỉ mục lớn hoặc kết quả ở một triệu bản ghi. P0 ứng dụng đầu tiên vẫn chưa đo. Hợp đồng sự cố và ca biên: [GHI_THEO_LO.md](GHI_THEO_LO.md); số đo thực: [batch_write.md](../results/batch_write.md).

**Cập nhật triển khai 2026-12-14:** thêm thuộc tính + lọc `where` (một phần P2), `search_many`/`expand_many` và các cổng `/search/batch`, `/expand/batch`, mã kiểm vector, mô phỏng mất điện, sao lưu khi đang chạy (`/backup`) (một phần P5), đo đọc đĩa song song để chuẩn bị bảng cạnh trên đĩa. Chưa làm: rút điện thật, bản sao trên máy thứ hai, chỉ mục lớn, đoạn bất biến, lõi Rust; P0 vẫn chưa đo. Chi tiết và số đo: [PAPER_NOTES.md](PAPER_NOTES.md), [disk_read.md](../results/disk_read.md), [expand_many.md](../results/expand_many.md).

**Cập nhật triển khai 2026-12-14 (đợt ba mục):** liên kết khai báo + đường đi + lấy lại bản ghi; chỉ mục tìm gần đúng trong RAM, đo ở 1 triệu ([scale_1m.md](../results/scale_1m.md)); phân quyền theo mã và máy dự phòng không đồng bộ. Bảng mục 2 ở trên là hiện trạng **trước** đợt này (các dòng "Lọc theo phạm vi" và "Nhiều máy, bản sao" đã thay đổi). Kế hoạch và ca biên: [KE_HOACH_BA_MUC.md](KE_HOACH_BA_MUC.md).

**Lượt đầu và hai đợt tối ưu ngày 2026-12-16.** Trên một triệu vector thật, lượt đầu cho thấy synGraph nhanh ở đi 2 bước khi một người hỏi, ngang Milvus khi tìm đúng 100%, và chậm ở lọc 1%, tìm đường, ghi lẻ và đọc đồ thị khi đông người. Sau hai đợt tối ưu, lọc 1% giảm từ 11,7 xuống 2,4 ms và tìm đường giảm từ 7,6 xuống 0,51 ms khi một người hỏi. Tìm quét hết ở 64 người tăng từ 801 lên 1.144 câu/giây, giữ nguyên kết quả. Chấm điểm gần đúng chạy được trên card. [Báo cáo so sánh](../results/compare_1m.md).

**Đợt ba 2026-12-16:** (a) tìm gần đúng nay dùng bản sao xếp liền theo cụm trên card: mức 99,15% còn 4,26 ms (trước 8,77; Milvus CAGRA 3,4–3,9), giống từng bit; tốn thêm ≈ 3 GB card ở 1M × 768. (b) Nhiều ghi đồng thời chia nhau một lần quét trên card: 23,0 → 6,0 ms mỗi bản ghi (nhóm 16), id và điểm giống từng bit ghi lần lượt. (c) Máy chủ HTTP: đã đo, quyết định chưa viết lại (xem [compare_1m.md](../results/compare_1m.md) mục 3). **Đợt bốn 2026-12-16:** (d) chọn top-k ngay trên card cho tìm gần đúng khi ≥ 32.768 ứng viên: 96 cụm 6,3 → 4,7 ms, chậm hơn ở ít ứng viên nên có ngưỡng ([compare_1m.md](../results/compare_1m.md) mục 6); sửa lỗi bản sao xếp theo cụm không được giải phóng. (e) Đọc nhiều tiến trình: máy chính + máy dự phòng cùng máy tăng đi liên kết 3,0 lần với 3 tiến trình (mục 7), trong thử nghiệm 20 nghìn nút dùng nhiều cổng. (f) Đo 200 nghìn / 500 nghìn / 1 triệu (mục 8); Phép quét đúng ở 10 triệu đã đo riêng trên dữ liệu tổng hợp (mục 9).

**Cập nhật 2026-12-17.** Máy chủ đã chia yêu cầu đọc đồ thị trên cùng một cổng. Ở một triệu nút, sáu tiến trình đọc CPU với 64 người hỏi đạt 20.933–21.649 lượt đi 2 bước và 16.890–18.109 lượt tìm đường ngắn nhất mỗi giây. Hai phép đều vượt số Neo4j từ lượt trước. Cửa chặn P2 ở bảng dưới vẫn cần phép đo top-10 và đối chiếu cùng độ đúng với Qdrant và Milvus ở 10 triệu bản ghi. [Số đo và điều kiện chạy](../results/compare_1m.md#10-đọc-đồ-thị-khi-nhiều-người-hỏi).

```mermaid
flowchart TD
    P0["P0: Đo để quyết"] -->|"Duyệt chuỗi đáng kể"| P1["P1: Lõi ghi theo lô + đoạn"]
    P0 -->|"Không đáng kể"| X["Dừng mở rộng, chỉ giữ bảng cạnh"]
    P1 --> P2["P2: Tìm hạt giống quy mô lớn + lọc"]
    P2 --> P3["P3: Lớp trạng thái, va chạm"]
    P3 --> P4["P4: Tự chỉnh, chạy bóng"]
    P4 --> P5["P5: Chạy thật: bền, sao lưu, gắn ứng dụng đầu tiên"]
```

| Giai đoạn | Làm gì | Xong khi (mục tiêu, chưa đạt) |
|---|---|---|
| **P0** (≈1 tuần) | Đo trong ứng dụng đầu tiên: thời gian bước duyệt chuỗi trên vài trăm câu hỏi thật; số bản ghi, số chiều, số ghi mỗi ngày; máy biên dự kiến (card, VRAM còn trống khi chạy mô hình, Windows hay Linux) | Có 4 con số trên |
| **P1** | Đoạn bất biến trên đĩa, nhật ký gộp lần ép, tính cạnh theo lô trên card với lọc có bảo đảm, phần nóng bằng Rust | 1 triệu bản ghi: cạnh chính xác, ghi theo lô ≥ 1.000 bản ghi/giây, đi 2 bước < 1 ms |
| **P2** | Chỉ mục tìm hạt giống từ chính bảng cạnh; lọc theo phạm vi/chủ sở hữu trong chỉ mục; đo sót tự động | 10 triệu: tìm top-10 đúng ≥ 98%; **so công bằng** với Qdrant và Milvus cùng máy, cùng độ đúng |
| **P3** (một phần: công cụ `Energy` + `pagerank_many` đã có, xem [pulse_energy.md](../results/pulse_energy.md); chưa kiểm chứng "tốt hơn"; trọng số học có trần/phiên bản/quay lui đã làm, xem [learned_weights.md](../results/learned_weights.md)) | Lớp trạng thái: năng lượng, suy giảm lười, va chạm nhiều luồng chạy chung một lần gọi card, trọng số học có trần/phiên bản | Chạy lại nhật ký câu hỏi ứng dụng đầu tiên: kết quả tốt hơn rõ so với chỉ giữ đường mạnh nhất (người chấm hoặc tiêu chí do ứng dụng đầu tiên đặt) |
| **P4** | Tự chỉnh tham số theo số đo, lịch gộp đoạn theo tải, nhường VRAM | Chỉnh tự động không làm tụt độ đúng trên tập mẫu |
| **P5** | Thử rút điện thật, sao lưu khi đang chạy, một bản sao dự phòng (gửi nhật ký sang máy thứ hai), gắn vào ứng dụng đầu tiên sau công tắc, so kết quả với đường Milvus cũ | Chạy liên tục 7 ngày đọc ghi không lỗi; ứng dụng đầu tiên cho kết quả giống đường cũ trước khi bật phần học |

**Không làm (có chủ đích):** cụm hàng chục máy cho hàng tỷ vector, tìm theo từ khóa kiểu BM25, giao diện quản trị đầy đủ. Khi cần, dùng Milvus/Qdrant cạnh synGraph.

## 6. Điều có thể làm khuyến nghị sai, và cách thử rẻ nhất

| Rủi ro | Cách thử rẻ | Thứ tự |
|---|---|---|
| Bước duyệt chuỗi chỉ chiếm phần nhỏ thời gian trả lời của ứng dụng đầu tiên → cả hướng này lợi ít | Gắn đồng hồ quanh bước duyệt chuỗi trong ứng dụng đầu tiên, chạy vài trăm câu hỏi | **Quyết trước tiên** |
| Dữ liệu ứng dụng đầu tiên nhỏ (vài trăm nghìn bản ghi) → không cần đoạn trên đĩa, chỉ mục lớn | Đếm bản ghi × byte sau nén | 2 |
| Dữ liệu nhân tạo đánh lừa: dữ liệu thật có nhiều cụm dày → lọc có bảo đảm giữ quá nhiều ứng viên, IVF sót nhiều hơn | Xuất vài trăm nghìn vector thật (chỉ trên máy này), chạy lại bộ đo | 3 |
| Va chạm luồng / học trọng số không làm câu trả lời tốt hơn | Chạy lại nhật ký câu hỏi cũ, so có/không có lớp trạng thái | Trước khi làm P3 đầy đủ |
| Card máy biên bị mô hình ngôn ngữ chiếm hết | Đo VRAM trống khi ứng dụng đầu tiên đang chạy mô hình | Trong P0 |
| Python là nút thắt khi nhiều kết nối | Đo máy chủ hiện tại với 64–1.024 kết nối | Đầu P1 (đã đo CPU 2026-12-15: thông lượng phẳng, không sập, xem [concurrency_many.md](../results/concurrency_many.md); chưa đo card) |

## 7. Ý kiến tham khảo từ ChatGPT và Gemini (trả lời mù, không thấy mã)

- **Cùng đồng ý:** không sao chép Milvus/Qdrant; đo trên tải thật trước; tự cải tiến phải qua chạy bóng và quay lui; độ bền (nhật ký, phục hồi, gộp) phải tính từ đầu.
- **Bất đồng:** ChatGPT muốn "mọi thứ trên card" và tự xây cả CSDL; Gemini cảnh báo card máy biên bị chia với mô hình, nên dùng lại phần lưu trữ có sẵn. **Chọn:** CPU tự chạy đủ, card là đường tăng tốc có ngân sách VRAM (theo Gemini); nhưng tự sở hữu phần tạo khác biệt — cạnh tính sẵn, lọc có bảo đảm, đi nhiều bước, lớp trạng thái (theo ChatGPT). Tầng lọc 1 bit của ChatGPT chỉ dùng khi có cận sai số, nếu không sẽ sót kết quả mà không biết.
- **Cả hai bỏ sót:** gốc chi phí của ứng dụng đầu tiên không phải tìm vector chậm mà là tìm lại cạnh ở mỗi câu hỏi; và lớp trạng thái theo thời gian là thứ cả Milvus lẫn Qdrant đều không có.
