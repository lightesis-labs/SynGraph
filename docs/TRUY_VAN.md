# Truy vấn khai báo

`expand()` đi lan từ vài bản ghi với **một** bộ tuỳ chọn chung. Khi câu hỏi phức tạp hơn (đúng loại quan hệ theo đúng thứ tự, giao hai nhánh, đếm theo nhóm…) thì mô tả nó bằng **một đối tượng JSON** và gọi `run_query`. Không có ngôn ngữ chữ mới để phân tích, nên gửi thẳng qua HTTP được.

```python
from syngraph.query import run_query

# Đồng nghiệp của Lan: tới công ty Lan làm, rồi ngược lại những người làm ở đó (trừ Lan).
reply = run_query(store, {
    "from": {"keys": ["lan"]},
    "steps": [
        {"relations": [], "links": ["works_at"]},
        {"relations": [], "links": ["works_at"], "direction": "in", "new_only": True},
    ],
})
# {"results": [("minh", 0.64)]}
```

Chạy thử: [examples/query.py](../examples/query.py). `store` là `EdgeStore` hoặc `DurableStore`; với kho bền, khoá của kho được giữ suốt truy vấn nên không lần ghi nào chen vào giữa.

## Cấu trúc

```mermaid
flowchart LR
    F["from<br/>điểm xuất phát"] --> S["steps<br/>các bước, theo thứ tự"]
    S --> W["where<br/>lọc kết quả"]
    W --> O["order + limit<br/>hoặc count / group_by"]
```

### Cả truy vấn

| Trường | Ý nghĩa | Mặc định |
|---|---|---|
| `from` | Điểm xuất phát (bắt buộc) | |
| `steps` | Danh sách bước đi | `[]` (trả về chính tập xuất phát) |
| `where` | Lọc kết quả cuối theo thuộc tính | không lọc |
| `order` | `"score"` hoặc `{"attribute": tên, "descending": true/false}` | `"score"` |
| `limit` | Số kết quả tối đa | `max_results` của cấu hình |
| `paths` | Kèm đường đi giải thích điểm | `false` |
| `count` | Chỉ đếm: `{"count": n}` | `false` |
| `group_by` | Đếm theo một thuộc tính: `{"groups": [(giá trị, số)], "count": n}` | |

- Kết quả thường: `{"results": [(khoá, điểm)]}`, hoặc `(khoá, điểm, đường)` khi `paths`. Đường đi cùng dạng với `expand(paths=True)`.
- Xếp theo thuộc tính: bản ghi thiếu thuộc tính đứng cuối (cả khi giảm dần); số nguyên đứng trước chuỗi; cùng giá trị thì điểm cao rồi dòng nội bộ nhỏ trước.
- `count` và `group_by` đếm **mọi** bản ghi khớp, không bị `max_results` cắt. `group_by` nhận thêm `limit` (số nhóm lớn nhất); bản ghi thiếu thuộc tính thuộc nhóm `None`. Không đi cùng `order`, `paths`.

### `from`: đúng một trong năm kiểu

| Kiểu | Ví dụ | Điểm xuất phát |
|---|---|---|
| `keys` | `["a", "b"]` hoặc `{"a": 1.0, "b": 0.5}` | 1 hoặc điểm đã cho |
| `search` | `{"field": "text", "vector": [...], "limit": 10, "min_score": 0.8, "probes": 8}` | độ giống (`min_score`, `probes` tuỳ chọn, như `search()`) |
| `where` | `{"kind": "person"}` | 1 |
| `union` | `[nhánh, nhánh, ...]` | có trong nhánh nào cũng được; lấy điểm **cao** nhất |
| `intersect` | `[nhánh, nhánh, ...]` | có trong mọi nhánh; lấy điểm **thấp** nhất (mắt xích yếu nhất) |

Một *nhánh* là `{"from", "steps", "where"}`, lồng nhau được. Sau `union`/`intersect` vẫn đi tiếp bằng `steps`.

### Mỗi bước

| Trường | Ý nghĩa | Mặc định |
|---|---|---|
| `relations` | Các cặp `[trường hỏi, trường tìm]` (cạnh "giống nhau"); `[]` là không đi | tất cả |
| `links` | Các loại liên kết khai báo; `[]` là không đi | tất cả |
| `direction` | Chiều liên kết: `out`, `in`, `both` | `out` |
| `min_strength` | Bỏ cạnh yếu hơn | không |
| `where` | Chỉ được tới bản ghi thoả điều kiện | không |
| `per_node_limit` | Mỗi nút lấy tối đa bao nhiêu cạnh mạnh nhất cho mỗi quan hệ | xem dưới |
| `beam` | Chỉ đi tiếp từ chừng này nút điểm cao nhất | xem dưới |
| `repeat` | `[min, max]`: lặp bước này | không lặp |
| `new_only` | Không quay lại bản ghi đã gặp ở các bước trước | `false` |

Muốn chỉ đi liên kết thì **phải** ghi `"relations": []`, nếu không cạnh "giống nhau" cũng được đi (giống `expand()`).

## Hai kiểu bước

| | Bước thường (không `repeat`) | Bước lặp (`repeat`) |
|---|---|---|
| Nghĩa | Một mắt xích của **mẫu đường đi**: đúng một cạnh | **Đi lan dần**, giống `expand()` |
| Quay lại nút trước đó | Được (trừ khi `new_only`) | Không quay lại nút của tập đầu vào hay nút đã tới |
| Liên kết khai báo mỗi nút | **Đọc hết** | `per_node_limit` của cấu hình |
| Cạnh giống nhau mỗi nút | `per_node_limit` của cấu hình | như bên trái |
| `beam` | Không cắt; nếu ghi thì kết quả của bước chỉ giữ chừng đó nút | `beam` của cấu hình; chỉ giới hạn nút được đi tiếp, kết quả vẫn gồm mọi nút đã tới |

- Điểm: `điểm con = điểm cha × độ mạnh cạnh × hop_decay`. Một bản ghi có nhiều đường tới thì giữ đường cho điểm cao nhất.
- Một truy vấn chỉ gồm `from.keys` và một bước `repeat: [1, h]` cho kết quả **giống hệt từng bit** `expand(seeds, max_hops=h)` cùng tuỳ chọn, kể cả đường đi.
- `repeat: [0, 1]` là bước "có thì đi": giữ cả tập đầu vào. `repeat: [2, 2]` là những bản ghi có khoảng cách **ngắn nhất** đúng 2; muốn "đi hai cạnh bất kể có đường ngắn hơn" thì viết hai bước thường.
- Cạnh "giống nhau" luôn bị giới hạn bởi số cạnh mỗi nút (đó là cách đồ thị được định nghĩa). `per_node_limit` lớn hơn `k` của kho thì nút có danh sách bị cắt phải quét toàn bộ, chậm hơn.

## Phạm vi của người gọi (phân quyền)

```python
run_query(store, query, where={"owner": "an"}, allowed_keys=None)
```

`where`/`allowed_keys` không nằm trong truy vấn nên người gửi truy vấn không sửa được. Bản ghi ngoài phạm vi coi như **không tồn tại**: không xuất phát (khoá đó báo `KeyError` như khoá không có), không đi xuyên qua, không trả về, không được đếm.

## Lỗi và giới hạn

- `QueryError` (con của `ValueError`): sai cấu trúc, sai giá trị, trường lạ (bắt lỗi gõ nhầm), hoặc vượt giới hạn. Thông báo chỉ rõ chỗ, ví dụ `query.steps[1]: direction must be 'out', 'in' or 'both'`.
- `KeyError`: khoá xuất phát không có.
- Vượt giới hạn thì **báo lỗi**, không âm thầm cắt bớt.

Giới hạn do nơi gọi đặt bằng `limits=Limits(...)`, truy vấn không đổi được:

| Tên | Mặc định | Chặn cái gì |
|---|---|---|
| `depth` | 4 | `union`/`intersect` lồng nhau |
| `branches` | 32 | tổng số nhánh |
| `steps` | 16 | tổng số bước |
| `hops` | 32 | tổng số chặng (cộng `max` của mọi `repeat`) |
| `keys` | 10 000 | khoá xuất phát của một nhánh |
| `nodes` | 100 000 | số bản ghi trong một tập trung gian |
| `edges` | 1 000 000 | tổng số cạnh đọc (mỗi lần tra một nút tính thêm 1) |
| `scans` | 2 000 | số lần phải quét toàn bộ vì danh sách láng giềng bị cắt |
| `beam` | 100 000 | `beam` lớn nhất được xin |
| `per_node_limit` | 10 000 | `per_node_limit` lớn nhất được xin |
| `results` | 10 000 | `limit` lớn nhất |

## Chưa làm được

- Chưa chạy trên card: vòng đi các chặng là Python. Bản này là chuẩn đúng để đối chiếu khi làm đường GPU.
- Không có phép trừ tập hợp, so sánh lớn/nhỏ trên thuộc tính (chỉ bằng), tổng/trung bình, hay ràng buộc giữa hai đầu của một đường ("A và C cùng màu").
- `new_only` loại mọi bản ghi đã gặp trong nhánh, không phải chỉ trên riêng đường đang đi.
- `beam` cắt theo điểm nên khi đặt `beam` thì kết quả không còn là "mọi đường khớp mẫu".
- Bộ lọc thuộc tính tạo mặt nạ trên toàn kho cho mỗi bước có lọc (tốn theo số bản ghi).

## Kiểm chứng

`python -m unittest discover -s tests -p test_query.py`:

- 480 truy vấn ngẫu nhiên trên 12 đồ thị nhỏ, so với cách tính vét cạn viết riêng (đọc vector và liên kết, đi hết mọi đường). Vector dùng giá trị ±0,25 nên phép tính đúng từng bit và có rất nhiều điểm bằng nhau (kiểm cả thứ tự khi hoà).
- Đường đi của truy vấn ngẫu nhiên: là cạnh thật, nhân lại ra đúng điểm.
- So từng bit với `expand()` trên mọi tuỳ chọn, gồm cả lọc và phạm vi.
- Kho bền: mở lại cho cùng kết quả; hỏi trong lúc luồng khác đang ghi.
