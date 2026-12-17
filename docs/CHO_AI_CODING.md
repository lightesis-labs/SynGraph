# Hướng dẫn cho AI viết mã: dùng synGraph trong dự án

Tệp này dành cho trợ lý viết mã (Claude Code, Codex, Gemini...). Đọc hết trước khi dùng synGraph. synGraph là dự án đang nghiên cứu: cách gọi có thể đổi, hãy kiểm với mã đang cài.

## 1. Khi nào dùng

Dùng khi cần **đi nhiều bước** qua quan hệ "giống nhau" giữa các bản ghi có vector (nguyên nhân → hệ quả, bộ nhớ trợ lý, đồ thị tri thức có cạnh mờ), dữ liệu vừa một máy, đọc nhiều hơn ghi.

Không dùng khi: chỉ tìm giống nhau một bước trên rất nhiều vector (dùng CSDL vector); quan hệ đều là khóa cố định, không có vector (dùng SQL hoặc CSDL đồ thị); cần lưu văn bản gốc (synGraph chỉ giữ vector, thuộc tính ngắn và liên kết — văn bản để nơi khác, tra bằng khóa); cần nhiều máy.

## 2. Cài và kiểm tra

Chưa có trên PyPI. Python 3.11 trở lên:

```
git clone https://github.com/lightesis-labs/SynGraph.git
pip install -e ./SynGraph            (chip Apple: pip install -e "./SynGraph[mac]")
cd SynGraph && python -m unittest discover -s tests
```

`server/` không nằm trong gói cài: chạy máy chủ từ thư mục mã nguồn. Card NVIDIA cần thêm biến `SYNBIT_PATH` trỏ tới bản chép [SynBit](https://github.com/lightesis-labs/SynBit).

## 3. Mẫu thư viện

```python
import tempfile

import numpy as np
from syngraph import ChainConfig, DurableStore

def unit(*values):                       # vector phải là float32, độ dài 1
    v = np.array(values, np.float32)
    return v / np.linalg.norm(v)

config = ChainConfig(relations=(("consequence", "reason"),), threshold=0.75, hop_decay=0.8,
                     max_hops=4, beam=8, per_node_limit=8, max_results=20)

with tempfile.TemporaryDirectory() as folder:
    with DurableStore(folder, config, dim=2, k=8) as store:
        store.upsert("rain", {"reason": unit(1, 0), "consequence": unit(0, 1)}, {"owner": "an"})
        store.upsert("flood", {"reason": unit(0, 1), "consequence": unit(-1, 0)}, {"owner": "an"})
        found = store.expand({"rain": 1.0}, paths=True)
        assert [key for key, *_ in found] == ["flood"]
        assert store.search(unit(1, 0), "reason", 1, where={"owner": "an"})[0][0] == "rain"
```

Gọi chính:

| Gọi | Việc |
|---|---|
| `upsert(key, vectors, attributes=None)`, `upsert_many([(key, vectors, attributes)])` | thêm / thay; vector thiếu trường được đặt về 0 |
| `load(records)` | nạp lần đầu vào kho **rỗng** (nhanh hơn thêm từng cái nhiều lần) |
| `expand({key: điểm}, where=, paths=, links=, relations=, max_hops=)` | đi nhiều bước → `(key, điểm)` hoặc `(key, điểm, đường đi)` |
| `search(vector, field, limit, where=, min_score=, probes=)` | tìm theo nghĩa → `(key, độ giống)` |
| `retrieve(vector, field, limit, seeds=10, where=, paths=, max_hops=)`, `retrieve_many(vectors, ...)` | tìm theo nghĩa rồi đi tiếp trên đồ thị và xếp hạng lại, một lời gọi → `(key, điểm gộp)`; máy chủ: `POST /search/graph` |
| `link(source, target, kind, weight=1.0)`, `links(key)`, `unlink(...)` | liên kết khai báo |
| `set_text(key, text)`, `hybrid_search(limit, vectors=, text=, parts=, diversity=, where=)` | tìm lai nghĩa + từ khóa → `(key, điểm gộp)`; điểm này **không** phải độ giống, đừng đặt ngưỡng trên nó |
| `set_parts(key, ma_trận)`, `search_parts(vector_câu_hỏi, limit, where=)` | nhiều vector mỗi bản ghi (kiểu ColBERT) |
| `communities(limit=, sample=, resolution=, where=)` | chia bản ghi thành nhóm; tính lại mỗi lần gọi, đồ thị lớn mất hàng chục giây |
| `get`, `delete`, `list_keys`, `set_attributes`, `backup`, `warm` | quản lý |

## 4. Máy chủ HTTP

```
set FUZZYGRAPH_TOKEN=<chuỗi bí mật>                  (Mac/Linux: export ...)
python -m server.app cau_hinh.json                   (mẫu: server/config.example.json)
curl -H "Authorization: Bearer $FUZZYGRAPH_TOKEN" -d '{"seeds":{"rain":1.0},"paths":true}' http://127.0.0.1:8765/expand
```

Bảng đường gọi, phân quyền và máy dự phòng: [SU_DUNG.md](SU_DUNG.md#chạy-máy-chủ). Không có HTTPS: mở ra mạng thì đặt sau một cổng HTTPS. Mã truy cập lấy từ biến môi trường, không ghi vào mã nguồn hay tệp cấu hình.

## 5. Lỗi hay gặp

- Vector không phải độ dài 1: bị từ chối. Chuẩn hóa trước khi ghi **và** khi tìm.
- `expand` trả rỗng: thường do `threshold` quá cao so với mô hình nhúng, hoặc cặp `relations` khai ngược (đầu là trường của bản ghi đang đứng, sau là trường của bản ghi đích). Kết quả toàn nhiễu: `threshold` quá thấp. Đo phân bố độ giống của cặp ngẫu nhiên rồi mới chọn.
- Mở kho cũ với `dim`, `k` hoặc cấu hình quan hệ khác: giữ nguyên cấu hình lúc tạo, muốn đổi thì nạp lại vào thư mục mới.
- Một thư mục kho chỉ một tiến trình mở; nhiều tiến trình thì dùng máy chủ HTTP.
- Thuộc tính chỉ nhận chuỗi ≤ 256 ký tự hoặc số nguyên (không nhận `bool`, số thực).
- `where` trong thư viện **không phải phân quyền**: người gọi thư viện đọc được mọi thứ. Cần chặn thật thì dùng máy chủ với mã có phạm vi.
- `Ivf` / `probes` là **gần đúng**, có thể sót. Chỉ bật khi người dùng chấp nhận, và nói rõ cho họ.
- Máy Intel có nhân mạnh + nhân yếu: đặt `OPENBLAS_NUM_THREADS` bằng số nhân mạnh, để mặc định có thể chậm hơn nhiều.

## 6. Kiểm chứng trước khi báo "xong"

1. Viết vài bản ghi mà bạn **biết trước** đáp án, kiểm cả cái phải ra và cái không được ra.
2. Đóng kho, mở lại, hỏi lại: kết quả phải giống.
3. Nếu dùng card hoặc bản nén: so khóa trả về với `CpuCompute` trên cùng dữ liệu.
4. Chạy `python -m unittest discover -s tests` nếu có sửa synGraph.
5. Chỉ nêu số tốc độ khi đã đo trên máy đó.

## 7. Đoạn dán vào AGENTS.md / CLAUDE.md của dự án dùng synGraph

```
- Dự án dùng synGraph (đồ thị mờ trên embedding, đang nghiên cứu). Trước khi viết mã liên quan,
  đọc docs/CHO_AI_CODING.md của synGraph. Vector float32 độ dài 1; threshold chọn theo mô hình nhúng
  (đo, không đoán); where không thay cho phân quyền; Ivf/probes là gần đúng, hỏi trước khi bật.
```
