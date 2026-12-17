# synGraph

**Một kho dữ liệu vừa tìm theo nghĩa, vừa lần theo liên kết qua nhiều bước, và cho bạn xem đường đi dẫn tới từng kết quả.**

Hãy hình dung bạn có hàng trăm nghìn đến vài triệu ghi chú, sự cố, tài liệu hay ký ức của một trợ lý AI. Bạn cần trả lời những câu như: *"Việc này liên quan đến những gì?"*, *"Sự cố này dễ kéo theo chuyện gì?"*, *"Hai thứ này nối với nhau qua đâu?"*. synGraph sinh ra để trả lời đúng loại câu hỏi đó, nhanh và có giải thích.

[Dùng được vào việc gì](#dùng-được-vào-việc-gì) · [So với các hệ khác](#so-với-các-hệ-khác) · [Khi nào không nên dùng](#khi-nào-không-nên-dùng) · [Chạy thử](#bắt-đầu-trong-1-phút) · [Số đo](#số-đo) · [Hướng dẫn](docs/SU_DUNG.md)

> synGraph đang trong giai đoạn nghiên cứu. Cách gọi và định dạng dữ liệu có thể thay đổi giữa các bản.

## Bài toán synGraph giải quyết

Nhiều ứng dụng AI cần **hai việc cùng lúc**:

1. **Tìm theo nghĩa**: từ một câu hỏi, tìm các bản ghi gần nghĩa nhất. Việc này do *kho vector* (Milvus, Qdrant, Redis…) làm. Một "vector" là dãy số biểu diễn nghĩa của một đoạn chữ; hai đoạn gần nghĩa thì dãy số gần nhau.
2. **Đi theo liên kết**: từ các bản ghi vừa tìm được, đi tiếp qua "nguyên nhân → hệ quả", "người → công ty → sản phẩm"… vài bước nữa. Việc này do *cơ sở dữ liệu đồ thị* (Neo4j…) làm.

Hôm nay, muốn có cả hai, bạn phải ghép hai hệ thống và tự viết đoạn mã nối giữa chúng. Kho vector không biết "đi tiếp", nên mỗi bước đi phải hỏi lại cả kho (chậm, và bạn tự viết vòng lặp). Cơ sở dữ liệu đồ thị thì chỉ đi được theo liên kết đã có sẵn, không tự biết hai bản ghi gần nghĩa để nối chúng.

```mermaid
flowchart LR
  subgraph S1["Cách thông thường"]
    A1["Ứng dụng"] --> B1["Kho vector: tìm theo nghĩa"]
    A1 --> C1["CSDL đồ thị: đi theo liên kết"]
    A1 --> D1["Mã tự viết để nối hai bên"]
  end
  subgraph S2["Với synGraph"]
    A2["Ứng dụng"] --> E2["synGraph: tìm, nối liên kết và đi nhiều bước"]
  end
```

**synGraph gộp hai việc vào một kho.** Khi bạn ghi một bản ghi, synGraph so nó với các bản ghi khác và tự tạo sẵn liên kết giữa những bản ghi đủ giống nhau ở những trường bạn chỉ định. Khi bạn hỏi, nó chỉ việc đi theo các liên kết đã tạo sẵn, nên đi nhiều bước rất nhanh. Bạn vẫn có thể tự khai báo thêm liên kết chắc chắn, ví dụ "Lan làm việc tại Acme".

![synGraph tạo liên kết khi ghi và lần theo khi hỏi. Từ Mưa lớn (1,00), synGraph đi tới Đường ngập (0,80) rồi Đi vòng (0,64).](docs/images/syngraph-overview.png)

Trong hình, mỗi liên kết mạnh 1,00 và hệ số giảm là 0,80 mỗi bước, nên điểm là 0,80 rồi 0,64. Đây là điểm xếp hạng theo cách bạn cấu hình, không phải bằng chứng nhân quả. Muốn coi một liên kết là dữ kiện, hãy kiểm chứng rồi khai báo rõ nó.

## Điểm khác biệt

| Điểm | Ý nghĩa với bạn |
|---|---|
| **Một kho thay hai hệ** | Không phải vận hành, đồng bộ và viết mã nối giữa kho vector và CSDL đồ thị. |
| **Liên kết "mờ" tự sinh** | Không cần ngồi khai từng liên kết. Hai bản ghi đủ giống ở trường bạn chọn (ví dụ *hệ quả* của sự cố này giống *lý do* của sự cố kia) sẽ được nối. Liên kết bạn tự khai vẫn dùng chung được. |
| **Đi nhiều bước rất nhanh** | Liên kết đã tính sẵn lúc ghi, nên lúc hỏi chỉ việc đi theo. Trên 1 triệu nút, đi 2 bước mất khoảng 0,35 ms, nhanh gần 10 lần so với Neo4j và Milvus trong cùng phép đo. |
| **Kết quả có đường đi** | Mỗi kết quả kèm các bước đã đi và điểm sau từng bước, nên bạn giải thích được "vì sao hệ thống đưa ra cái này". |
| **Tìm chính xác, không bỏ sót ngầm** | Mặc định synGraph so với toàn bộ dữ liệu, không dùng chỉ mục gần đúng, nên không có chuyện lặng lẽ sót kết quả. Muốn nhanh hơn trên kho rất lớn, bạn tự bật chế độ gần đúng. |
| **Dùng được card đồ họa nhưng không bắt buộc** | Chạy được trên CPU. Có card NVIDIA thì tìm, ghi lô và thuật toán đồ thị nhanh hơn nhiều, và kết quả vẫn giống từng bit với bản chạy chuẩn. |
| **Đủ chắc để dùng thật** | Có nhật ký ghi trước, bản chụp, sao lưu khi đang chạy, phân quyền theo thuộc tính, máy dự phòng và máy chủ HTTP. Một máy là đủ, không cần cả cụm. |

## Dùng được vào việc gì

### Truy vết chuỗi sự cố, tìm hệ quả dây chuyền

- **Bài toán.** Một sự cố vừa xảy ra, bạn cần biết nó có thể kéo theo những việc gì: *mưa lớn → đường ngập → giao hàng trễ*. Các sự cố không nối nhau bằng khóa; chúng nối nhau vì nghĩa của "hệ quả" bên này giống nghĩa của "lý do" bên kia.
- **Cách làm.** Mỗi sự cố có hai vector: *lý do* và *hệ quả*. Khai báo cặp (hệ quả → lý do) làm quan hệ. synGraph tự nối và đi tiếp tối đa vài bước.
- **Lợi ích.** Thấy ngay chuỗi dây chuyền kèm đường đi thay vì đọc từng sự cố; có thể kiểm chứng từng bước. [Ví dụ](examples/reasoning_chain.py)

### Bộ nhớ dài hạn cho trợ lý AI

- **Bài toán.** Trợ lý cần nhớ điều đã biết về từng người dùng, tìm đúng phần liên quan khi được hỏi, và không đưa nhầm dữ liệu của người này cho người kia.
- **Cách làm.** Lưu mỗi ký ức thành một bản ghi kèm thuộc tính (người dùng, dự án). Tìm theo nghĩa, lọc theo thuộc tính, rồi tùy chọn đi tiếp từ kết quả để lấy thêm ngữ cảnh gần liên quan. Có thể kết hợp tìm theo nghĩa với tìm theo từ khóa.
- **Lợi ích.** Một lời gọi cho "tìm, mở rộng, xếp hạng lại", dữ liệu của mỗi người tách biệt (kể cả khi đi qua nhiều bước), và nằm trên máy của bạn. [Ví dụ](examples/agent_memory.py)

### Đồ thị tri thức có cả quan hệ rõ lẫn quan hệ mờ

- **Bài toán.** Bạn có quan hệ đã biết (*làm việc tại*, *sản xuất*) và muốn hỏi đồng nghiệp của ai đó, sản phẩm của công ty nào đó, hoặc đường ngắn nhất giữa hai thực thể. Đồng thời bạn muốn bổ sung các thực thể "gần nghĩa" mà chưa ai khai.
- **Cách làm.** Khai báo quan hệ có loại và có chiều, rồi đi theo đúng loại cần hỏi, hoặc mô tả câu hỏi phức tạp bằng một đối tượng JSON. Muốn chỉ dùng quan hệ khai báo thì tắt liên kết mờ.
- **Lợi ích.** Cùng một kho phục vụ cả truy vấn đồ thị chính xác lẫn khám phá bằng độ giống. [Ví dụ](examples/knowledge_graph.py) · [Truy vấn khai báo](docs/TRUY_VAN.md)

### Hỏi đáp trên tài liệu (RAG) cần ngữ cảnh rộng hơn

- **Bài toán.** Tìm đoạn gần nghĩa chưa đủ: câu trả lời tốt cần cả các đoạn liên quan đến nó, và kết quả không nên là mười đoạn gần như giống hệt nhau.
- **Cách làm.** Tìm lai (nghĩa + từ khóa + nhiều vector cho mỗi tài liệu), có tùy chọn giảm trùng ý, rồi duyệt tiếp từ các đoạn tìm được.
- **Lợi ích.** Ở 100.000 bản ghi, tìm lai ngang Milvus và Qdrant về độ trễ và trả đáp án chính xác. Khi nhiều người hỏi cùng lúc, máy chủ tự gom lại trả lời nhanh hơn 2,4–6,5 lần so với từng câu.

### Phân tích cấu trúc: nhóm, nút quan trọng, đường đi

- **Bài toán.** Cho một đồ thị lớn, tìm các nhóm gắn kết chặt, những nút quan trọng nhất (PageRank), hay các thành phần tách rời.
- **Lợi ích.** Trên card, chia nhóm 1 triệu nút mất khoảng 5,3 giây, nhanh hơn igraph Leiden 2,4–2,7 lần trong cùng buổi đo. PageRank 20 vòng ở 1 triệu nút mất 0,7 giây (dữ liệu nhân tạo). [Chia nhóm](results/compare_ai_ops.md) · [PageRank](results/graph.md)

## So với các hệ khác

Bảng này nói thẳng cả chỗ synGraph hơn lẫn chỗ nó thua. Số đo, điều kiện và giới hạn của từng ô nằm ở [Số đo](#số-đo).

| Hệ | Họ mạnh ở | synGraph khác ở đâu | Khi nào nên chọn họ |
|---|---|---|---|
| **Milvus, Qdrant** (kho vector) | Tìm vector trên hàng trăm triệu đến hàng tỷ bản ghi; chỉ mục gần đúng; chạy nhiều máy; hệ sinh thái trưởng thành | Có sẵn **đi nhiều bước** (họ không có) và đường đi kèm kết quả. Tìm vector chính xác ngang Milvus quét hết trên card (9,5 ms ở 1 triệu bản ghi thật 768 chiều) | Kho vượt xa vài triệu bản ghi, hoặc bạn chỉ cần tìm vector và cần chạy cụm nhiều máy |
| **Neo4j** (CSDL đồ thị) | Ngôn ngữ truy vấn Cypher, hệ sinh thái đồ thị, ghi nhanh từng bản ghi | **Tự sinh liên kết từ độ giống** của vector (ở Neo4j bạn phải tự tính và nạp cạnh). Với sáu tiến trình đọc và 64 người hỏi, đi 2 bước nhanh gấp 4,7–4,8 lần và tìm đường ngắn nhất nhanh gấp 1,5–1,6 lần | Quan hệ của bạn đều đã rõ ràng, cần Cypher, hoặc tải ghi dày |
| **Redis** (tìm vector) | Rất quen thuộc, ghi vào dùng được ngay | Liên kết đã tính sẵn: đi 2 bước ở 20.000 bản ghi mất 0,12 ms, còn Redis phải gọi lại tìm kiếm mỗi bước (29 ms thời gian máy chủ) | Chỉ cần tìm giống nhau đơn giản và ghi liên tục |
| **igraph, Neo4j GDS** (thuật toán đồ thị) | Thư viện thuật toán đầy đủ | Chia nhóm 1 triệu nút trên card 5,3 giây, so với igraph Leiden 13–18 giây và Neo4j GDS 9–14 giây | Cần nhiều thuật toán hơn synGraph có |

**Tóm lại, lợi thế của synGraph nằm ở chỗ giao nhau của hai thế giới**: bạn có dữ liệu dạng vector *và* câu hỏi cần đi qua nhiều bước. Ở các việc thuần túy của họ, họ có thể ngang hoặc hơn.

## Khi nào không nên dùng

- **Dữ liệu vượt xa vài triệu bản ghi hoặc cần nhiều máy.** Mỗi kho phải nằm trọn trong một máy. Máy dự phòng dùng để chuyển khi hỏng; mọi thao tác ghi vẫn đi qua một máy chính. Bảng liên kết cần khoảng 0,5 KB RAM mỗi bản ghi.
- **Ghi dày từng bản ghi.** Thêm lẻ một bản ghi mất 11–24 ms ở 1 triệu bản ghi vì synGraph tính lại liên kết, trong khi Milvus mất khoảng 2 ms và Neo4j 4–8 ms. Ghi theo lô nhẹ hơn nhiều.
- **Chỉ tìm vector đơn giản.** Kho vector chuyên dụng với chỉ mục gần đúng nhanh hơn ở quy mô rất lớn. synGraph không có lợi thế khi bạn không cần đi theo liên kết.
- **Cần ngôn ngữ truy vấn như Cypher.** synGraph dùng lời gọi hàm, HTTP và truy vấn JSON.
- **Cần dữ liệu thật đã được kiểm chứng ở quy mô lớn.** Các số đo chủ yếu từ dữ liệu tổng hợp hoặc bộ chuẩn công khai, trên một máy. Hãy đo trên dữ liệu của bạn.

## Bắt đầu trong 1 phút

Cần Python 3.11 trở lên. Ví dụ chạy trên CPU bằng NumPy, dùng dữ liệu có sẵn và tự dọn kho tạm.

```sh
git clone https://github.com/lightesis-labs/SynGraph.git
cd SynGraph
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe examples/reasoning_chain.py
```

**macOS và Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python examples/reasoning_chain.py
```

Kết quả dự kiến (từ sự cố "heavy-rain", synGraph tự nối sang các việc tiếp theo)

```text
flooded-street 0.80 via heavy-rain -> flooded-street
detour 0.64 via heavy-rain -> flooded-street -> detour
```

Muốn dùng với dữ liệu của bạn, hãy chọn các trường cần so sánh và chuẩn bị vector cho từng trường. Nếu chỉ dùng quan hệ đã biết, bạn có thể khai báo cạnh trực tiếp. [Chuẩn bị dữ liệu](docs/SU_DUNG.md#chuẩn-bị-dữ-liệu).

## Cần cân nhắc gì trước khi chọn?

- **Tải đọc và tải ghi.** Tính liên kết lúc ghi giúp truy vấn đi nhiều bước nhanh. Nếu dữ liệu đổi liên tục, hãy đo tốc độ cập nhật và thử ghi lô. Nếu chỉ tìm vector, hãy so độ trễ và độ trúng với kho vector chuyên dụng.
- **Bộ nhớ.** Mỗi máy giữ trọn bộ dữ liệu. Bảng liên kết và khóa cần RAM. Có thể chạy bằng CPU trước, sau đó đo xem GPU có giúp với tải của bạn. [Chọn CPU hoặc GPU](docs/SU_DUNG.md#chọn-cpu-hay-gpu).
- **Vận hành.** Có thể dùng trong ứng dụng Python hoặc phục vụ qua HTTP. Nếu cần máy dự phòng, hãy kiểm tra mức tụt hậu có thể chấp nhận và cách khôi phục. [Chạy máy chủ](docs/SU_DUNG.md#chạy-máy-chủ) · [Sao lưu và khôi phục](docs/SU_DUNG.md#đảm-bảo-và-giới-hạn).

## Số đo

Mọi số dưới đây đo trên một máy (i5-13600K, RTX 4070 12 GB, Windows 11). Mỗi dòng nói rõ điều kiện; xem báo cáo đầy đủ trước khi trích.

| Việc | Kết quả | Điều kiện và lưu ý |
|---|---|---|
| Đi 2 bước, một người hỏi | synGraph 0,35 ms; Milvus 3,0; Neo4j 3,4 | 1 triệu nút, qua mạng cục bộ. Một phần lợi thế do đường truyền gọn hơn, không phải do thuật toán |
| Đi 2 bước, 64 người hỏi | 20.933–21.649 lượt/giây, so với 4.480 của Neo4j (gấp 4,7–4,8) | Bật sáu tiến trình đọc phụ; số Neo4j lấy từ lượt đo trước |
| Đường ngắn nhất, 64 người | 16.890–18.109 lượt/giây, so với 11.518 của Neo4j (gấp 1,5–1,6) | Như trên. Một người hỏi: synGraph 0,51 ms, Neo4j 0,84 ms |
| Tìm vector chính xác 100% | Ngang Milvus quét hết trên card (9,5 và 9,6 ms); hơn ở 16 và 64 người hỏi | 1 triệu vector thật 768 chiều. Milvus CAGRA (gần đúng, ~99%) vẫn nhanh gần 3 lần ở 64 người |
| Đi 2 bước, 20.000 bản ghi | 0,12 ms so với Redis HNSW 29 ms (thời gian máy chủ) | Dữ liệu nhân tạo; Redis phải tìm lại mỗi bước |
| Chia nhóm 1 triệu nút | 5,3 giây; igraph Leiden 13–18; Neo4j GDS 9–14 | Neo4j GDS chưa đo lại ở lượt cuối |
| Ghi từng bản ghi | 11–24 ms; Milvus ~2; Neo4j 4–8 | **synGraph thua**; chỉ synGraph tính lại liên kết khi ghi |

![Lượt mỗi giây ở 64 người hỏi. Đi hai bước đạt 20.933–21.649 với synGraph và 4.480 với Neo4j. Tìm đường ngắn nhất đạt 16.890–18.109 với synGraph và 11.518 với Neo4j.](docs/images/graph-64-users.png)

Chưa đo: hiệu năng khi vừa đọc đồ thị vừa ghi dày, dữ liệu đồ thị thật, và các hệ như FAISS hay cuGraph.

| Bạn muốn kiểm tra | Số đo và điều kiện tương ứng |
|---|---|
| Tìm vector, độ trúng và chi phí thêm bản ghi | [So với Neo4j và Milvus ở 1 triệu bản ghi](results/compare_1m.md) · [So với Redis ở 20 nghìn bản ghi](results/redis.md) |
| Ghi lẻ và ghi lô | [Ghi trên CPU và GPU](results/gpu.md) · [Ghi theo lô](results/batch_write.md) · [Cập nhật ở 1 triệu bản ghi](results/card_write.md) |
| Duyệt sâu, tìm rồi duyệt, hoặc chia nhóm | [Câu duyệt nhiều nhánh](results/card_front.md) · [Tìm rồi đi tiếp](results/retrieve.md) · [PageRank và đường ngắn nhất](results/graph.md) · [Tìm lai và chia nhóm](results/compare_ai_ops.md) |
| Vừa đọc vừa ghi, nhiều kết nối hoặc vector lớn hơn bộ nhớ GPU | [Độ trễ khi tải hỗn hợp](results/tail_latency.md) · [Nhiều kết nối](results/concurrency_many.md) · [Bản nén trên GPU](results/card_codes.md) |

## Tài liệu

- [Hướng dẫn sử dụng](docs/SU_DUNG.md) — đưa dữ liệu vào, chọn cách hỏi, thử HTTP và vận hành.
- [Ví dụ truy vấn có lọc](docs/TRUY_VAN.md) — kết hợp điều kiện và đi theo quan hệ.
- [Tham chiếu cho trợ lý viết mã](docs/CHO_AI_CODING.md) — tên hàm, tham số và ví dụ tích hợp.
- [Thiết kế](docs/THIET_KE.md) · [Lộ trình](docs/LO_TRINH.md).

## Giấy phép

[FSL-1.1-MIT](LICENSE): mã nguồn công khai, **không phải giấy phép nguồn mở theo nghĩa chuẩn**.

- Được: dùng nội bộ (kể cả trong công ty), sửa, chia sẻ lại, dạy học và nghiên cứu phi thương mại, làm dịch vụ cài đặt cho người đang dùng đúng giấy phép.
- Không được: đưa synGraph vào sản phẩm hoặc dịch vụ thương mại thay thế nó hay có chức năng tương tự (ví dụ bán lại, cho thuê trên đám mây).
- Mỗi bản tự chuyển sang giấy phép MIT sau 2 năm kể từ ngày công bố.
- Các bản đã công bố trước đây theo MIT vẫn giữ MIT.

Bản tóm tắt này chỉ để dễ hiểu; nội dung có hiệu lực là tệp [LICENSE](LICENSE).
