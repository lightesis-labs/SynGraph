# synGraph

![Mạng bản ghi nối với nhau, một đường đi nhiều bước được tô sáng](docs/images/hero.jpg)

**Đồ thị mờ trên embedding: quan hệ được tính sẵn lúc ghi, nên lúc hỏi đi 2 bước chỉ mất 0,12 ms (đo tới 1 triệu bản ghi).**

[![test](https://github.com/lightesis-labs/SynGraph/actions/workflows/test.yml/badge.svg)](https://github.com/lightesis-labs/SynGraph/actions/workflows/test.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![FSL-1.1-MIT](https://img.shields.io/badge/license-FSL--1.1--MIT-blue)

[Bắt đầu](#bắt-đầu-trong-1-phút) · [Số đo](#số-đo) · [Hướng dẫn chi tiết](docs/SU_DUNG.md) · [Cho AI viết mã](docs/CHO_AI_CODING.md) · [Thiết kế](docs/THIET_KE.md)

> **Dự án đang nghiên cứu**, chưa phải sản phẩm hoàn chỉnh: cách gọi và định dạng dữ liệu còn có thể đổi.

## Vấn đề synGraph giải

CSDL vector trả lời "cái gì **giống** câu này?". Nhiều bài toán cần hỏi tiếp: "rồi cái đó **dẫn tới** gì, và cái tiếp theo nữa?". Làm bằng CSDL vector thì mỗi bước lại phải tìm một lần; làm bằng CSDL đồ thị thì phải tự khai từng cạnh trước.

synGraph làm cả hai trong một kho:

```mermaid
flowchart LR
    W["Ghi bản ghi<br/>(nhiều vector)"] -->|so một lần| T[("Bảng cạnh<br/>K láng giềng mạnh nhất")]
    L["Liên kết bạn khai báo<br/>(có loại, có chiều)"] --> T
    Q["Câu hỏi:<br/>điểm xuất phát"] -->|chỉ đọc bảng| T
    T --> R["Kết quả nhiều bước<br/>+ điểm + đường đi"]
```

Bạn khai "trường **hệ quả** của bản ghi này giống trường **lý do** của bản ghi kia thì nối", từ đó cạnh tự xuất hiện khi ghi.

## Điểm khác biệt

| | synGraph | CSDL vector thường gặp | CSDL đồ thị thường gặp |
|---|---|---|---|
| Cạnh từ đâu ra | **Tự tính** từ độ giống, cộng liên kết bạn khai | Không có cạnh | Tự khai (một số có công cụ tính kèm) |
| Quan hệ giữa **hai trường khác nhau** (hệ quả → lý do) | Khai trong cấu hình | Tự viết vòng lặp | Tự tính rồi nạp cạnh vào |
| Đi nhiều bước, điểm giảm dần theo đường | Có sẵn | Tự viết | Có đi nhiều bước; điểm mờ tự viết |
| Trả kèm đường đi để giải thích | Có | Không | Có |
| Cài đặt | Thư viện Python, chỉ cần NumPy | Thường là một máy chủ | Thường là một máy chủ |

Cột "thường gặp" mô tả cách dùng phổ biến, không phải đánh giá từng sản phẩm. Phép so trực tiếp duy nhất đã đo là với Redis (bên dưới).

## Khả năng

- **Đồ thị mờ nhiều lớp:** mỗi bản ghi nhiều vector, quan hệ giữa các trường do bạn khai; chọn ngưỡng, số bước, độ suy giảm.
- **Liên kết khai báo:** có loại, chiều, trọng số; đi chung hoặc tách riêng với cạnh giống nhau.
- **Tìm theo nghĩa và lọc:** tìm chính xác hoặc gần đúng, lọc theo thuộc tính.
- **Kho bền:** nhật ký + bản chụp, kiểm lỗi từng dòng vector, sao lưu khi đang chạy.
- **Máy chủ HTTP:** mã truy cập theo vai (đọc / ghi / quản trị), giới hạn phạm vi theo thuộc tính, máy dự phòng.
- **Nhiều phần cứng:** CPU (bản chuẩn), bản nén int8 tốn 1/4 RAM, card NVIDIA qua [SynBit](https://github.com/lightesis-labs/SynBit), chip Apple qua MLX (chưa thử trên Mac thật).
- **Thuật toán riêng:** viết kernel chạy thẳng trên vector đang nằm trên card.

## Dùng vào việc gì

![Ba kiểu dùng: bộ nhớ trợ lý AI, suy luận nhiều bước, đồ thị tri thức](docs/images/usecases.jpg)

| Kiểu dùng | Ví dụ việc thật | Chạy thử |
|---|---|---|
| Bộ nhớ cho trợ lý AI | Nhớ điều người dùng đã nói, tìm theo nghĩa, mỗi người một phạm vi | [agent_memory.py](examples/agent_memory.py) |
| Suy luận nguyên nhân – hệ quả | Truy chuỗi sự cố, "vì sao đơn hàng trễ", tìm quy trình nối tiếp nhau | [reasoning_chain.py](examples/reasoning_chain.py) |
| Đồ thị tri thức | Người – công ty – sản phẩm, đi theo đúng loại quan hệ muốn hỏi | [knowledge_graph.py](examples/knowledge_graph.py) |

**Chưa nên dùng khi:** dữ liệu lớn hơn một máy; ghi liên tục với khối lượng lớn ở quy mô triệu bản ghi; chỉ cần tìm giống nhau một bước trên hàng chục triệu vector (CSDL vector chuyên dụng hợp hơn); cần sao chép đồng bộ, tự chuyển máy.

## Bắt đầu trong 1 phút

```
git clone https://github.com/lightesis-labs/SynGraph.git
cd SynGraph
python -m venv .venv
.venv\Scripts\pip install -e .              (Mac: .venv/bin/pip install -e ".[mac]"; Linux: .venv/bin/pip install -e .)
.venv\Scripts\python examples/reasoning_chain.py
```

Kết quả: từ "mưa lớn" đi ra cả chuỗi, kèm đường đi.

```
flooded-street 0.80 via heavy-rain -> flooded-street
detour 0.64 via heavy-rain -> flooded-street -> detour
```

Trong mã của bạn:

```python
from syngraph import ChainConfig, DurableStore

config = ChainConfig(relations=(("consequence", "reason"),), threshold=0.75, hop_decay=0.8,
                     max_hops=4, beam=8, per_node_limit=8, max_results=20)
with DurableStore("data/store", config, dim=1024, k=16) as store:
    store.upsert("a", {"reason": v1, "consequence": v2})   # vector float32 độ dài 1
    store.upsert("b", {"reason": v3, "consequence": v4})
    store.expand({"a": 1.0}, paths=True)                   # đi nhiều bước
    store.search(v5, "reason", limit=10)                   # tìm theo nghĩa
```

`threshold` **phải chọn theo mô hình nhúng** của bạn: có mô hình mà hai câu ngẫu nhiên đã giống nhau 0,7.

## Số đo

Máy đo: Intel i5-13600K, RTX 4070, 48 GB RAM, Windows 11, Python 3.14, NumPy 2.5 (đo 12–14/12/2026). Máy dùng chung nên thời gian có thể lệch vài chục phần trăm. Mỗi mục có tệp số gốc và lệnh chạy lại.

### Đi nhiều bước: nhờ tính sẵn

![Biểu đồ so thời gian đi 2 bước với Redis](docs/images/chart_traverse.svg)

Đổi lại, synGraph tốn 9,9 giây dựng bảng một lần và phải cập nhật bảng khi ghi; Redis ghi vào là dùng được. Redis không có phép đi nhiều bước nên mỗi câu gọi tìm láng giềng 24 lần. Câu tìm giống nhau **một bước** thì Redis HNSW cũng nhanh. Chi tiết: [results/redis.md](results/redis.md).

### Một triệu bản ghi thật

| Việc | Số đo |
|---|---|
| Đi 2 bước | **0,12 ms** (p95 0,16 ms), bằng ở 20 nghìn bản ghi |
| Bảng cạnh trong RAM | 135 MB (vector gốc 3,07 GB nằm trên đĩa) |
| Nạp và dựng bảng (gần đúng) | ~15 phút, giữ được **83%** cạnh thật |
| Sửa một bản ghi | 426 ms CPU / 154 ms card |

![Biểu đồ thời gian tìm và độ trúng ở một triệu bản ghi](docs/images/chart_search_1m.svg)

Điểm yếu thấy rõ: tìm gần đúng muốn trúng 98% thì chậm ngang quét chính xác trên card (118 ms); bảng dựng gần đúng sót 17% cạnh; ghi lẻ chậm. Chi tiết: [results/scale_1m.md](results/scale_1m.md).

### Ghi

![Biểu đồ thời gian thêm một bản ghi trên CPU và card](docs/images/chart_write.svg)

Ghi theo lô nhanh hơn ghi lẻ 4,6–5,9 lần (20.000 bản ghi, card, lô 256). Số đo: [gpu.md](results/gpu.md), [batch_write.md](results/batch_write.md).

### Độ đúng

- Đường đọc bảng cho **cùng tập kết quả** với quét toàn bộ: 200/200 câu khi K=16 và thấy mọi bản ghi; khi bộ lọc che bớt, kho tự quét dự phòng nên vẫn đúng nhưng chậm hơn (xấu nhất đã đo: 55 ms khi K=8 và chỉ thấy 10%) ([chain_edges.md](results/chain_edges.md)).
- Thêm, sửa, xóa 100 lần mỗi loại: 80.000/80.000 danh sách láng giềng trùng với tính lại từ đầu ([updates.md](results/updates.md)).
- Đường nhanh (card, bản nén) được kiểm đối chiếu với CPU trong bộ kiểm tra tự động.

**Chưa đo:** so trực tiếp với Neo4j, Milvus, FAISS; nhiều người dùng cùng lúc; thiết bị biên thật (Raspberry Pi, Jetson); GPU Mac.

## Chạy được trên máy nào

Lõi chỉ cần Python 3.11 trở lên và NumPy. Kho có [cấu hình kiểm thử tự động](.github/workflows/test.yml) cho Linux (x86 và ARM), Windows và macOS; máy kiểm thử đó không có card NVIDIA nên phần card phải kiểm trên máy của bạn. Máy ít RAM: dùng cách tính bản nén (`compressed`, tốn 1/4 RAM cho vector, chậm khoảng 4 lần).

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [docs/SU_DUNG.md](docs/SU_DUNG.md) | Thư viện, máy chủ và API, phân quyền, máy dự phòng, đảm bảo và giới hạn |
| [docs/CHO_AI_CODING.md](docs/CHO_AI_CODING.md) | Hướng dẫn cho trợ lý viết mã (Claude Code, Codex...) |
| [docs/THIET_KE.md](docs/THIET_KE.md) | Vì sao thiết kế như vậy |
| [docs/LO_TRINH.md](docs/LO_TRINH.md) | Lộ trình |

Cấu trúc mã: `syngraph/` lõi, `server/` máy chủ HTTP, `examples/` ví dụ, `tests/` kiểm tra, `bench/` bộ đo, `results/` số đo.

```
.venv\Scripts\python -m unittest discover -s tests
```

Phần card: đặt `SYNBIT_PATH` là thư mục chứa gói `synbit`; không có thì các bài kiểm tra card được bỏ qua.

## Giấy phép

[FSL-1.1-MIT](LICENSE): mã nguồn công khai, **không phải giấy phép nguồn mở theo nghĩa chuẩn**.

- Được: dùng nội bộ (kể cả trong công ty), sửa, chia sẻ lại, dạy học và nghiên cứu phi thương mại, làm dịch vụ cài đặt cho người đang dùng đúng giấy phép.
- Không được: đưa synGraph vào sản phẩm hoặc dịch vụ thương mại thay thế nó hay có chức năng tương tự (ví dụ bán lại, cho thuê trên đám mây).
- Mỗi bản tự chuyển sang giấy phép MIT sau 2 năm kể từ ngày công bố.
- Các bản đã công bố trước đây theo MIT vẫn giữ MIT.

Bản tóm tắt này chỉ để dễ hiểu; nội dung có hiệu lực là tệp [LICENSE](LICENSE).
