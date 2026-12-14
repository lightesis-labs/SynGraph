# synGraph

> **Dự án đang nghiên cứu**, chưa phải sản phẩm hoàn chỉnh: cách gọi và định dạng dữ liệu còn có thể đổi.

Duyệt đồ thị mờ nhiều lớp trên embedding. Ý chính: cạnh giữa hai bản ghi không phụ thuộc câu hỏi, nên tính **một lần lúc ghi**, lúc hỏi chỉ đọc bảng.

## Cấu trúc

```
syngraph/       lõi (chỉ cần NumPy)
  config.py       cấu hình: quan hệ giữa các trường vector, ngưỡng, số bước...
  edges.py        tìm sống (chuẩn đúng) và dựng bảng cạnh
  traverse.py     duyệt nhiều bước; đọc bảng, thiếu thì quét dự phòng
  store.py        kho: nạp, thêm, sửa, xóa, tìm và duyệt theo khóa
  links.py        liên kết do người dùng khai báo giữa hai bản ghi
  index.py        chỉ mục tìm gần đúng cho kho lớn
  durable.py      kho bền: nhật ký + bản chụp, vector nằm trên đĩa
  journal.py, files.py, vectors.py   ghi xuống đĩa an toàn
  ivf.py          dựng bảng gần đúng theo cụm cho dữ liệu lớn
  algorithm.py    thuật toán riêng (kernel người dùng viết) và bộ nhớ nóng
  compute.py      tính điểm: CPU (chuẩn) hoặc card NVIDIA qua Synbit
  compressed.py   quét trên bản nén int8 (tốn 1/4 RAM, kết quả không đổi)
  mlx_compute.py  tính điểm trên chip Apple qua MLX
server/           máy chủ HTTP (ngoài lõi), phân quyền, máy dự phòng và cấu hình mẫu
examples/         ví dụ chạy được cho vài kiểu dùng
tests/            đường nhanh phải cho kết quả như bản chuẩn
bench/            đo tốc độ, dữ liệu nhân tạo
results/          số đo
docs/             THIET_KE.md (thiết kế), LO_TRINH.md (lộ trình bản hoàn chỉnh), PAPER_NOTES.md (ghi chép bài báo)
```

## Cài và kiểm tra

Lấy mã: `git clone https://github.com/lightesis-labs/SynGraph.git`. Trong một môi trường Python riêng (3.11 trở lên): `python -m venv .venv`, rồi `.venv\Scripts\pip install -e .` (Mac: `.venv/bin/pip install -e ".[mac]"` để có MLX).

- Kiểm tra: `.venv\Scripts\python -m unittest discover -s tests`
- Card NVIDIA: đặt `SYNBIT_PATH` là thư mục chứa gói `synbit` (bản chép của [SynBit](https://github.com/lightesis-labs/SynBit)). Không có thì các bài kiểm tra card được bỏ qua; MLX cũng vậy.
- Trên Windows muốn thử đường MLX (chạy bằng CPU): `pip install mlx mlx-cpu`.

## Ví dụ theo kiểu dùng

Chạy sau khi cài: `.venv\Scripts\python examples/agent_memory.py`. Vector trong ví dụ là giả ([examples/toy.py](examples/toy.py)) để đọc kết quả bằng mắt; dùng thật thì thay bằng mô hình nhúng của bạn.

| Ví dụ | Kiểu dùng |
|---|---|
| [agent_memory.py](examples/agent_memory.py) | Bộ nhớ cho trợ lý AI: tìm theo nghĩa, lọc theo người dùng (bộ lọc dữ liệu, không thay cho phân quyền) |
| [reasoning_chain.py](examples/reasoning_chain.py) | Suy luận nhiều bước: hệ quả của việc này nối sang lý do của việc kia, kèm đường đi |
| [knowledge_graph.py](examples/knowledge_graph.py) | Đồ thị tri thức: đi theo quan hệ do bạn khai báo |

## Chạy được trên máy nào

Lõi chỉ cần Python 3.11 trở lên và NumPy. Kho này có [cấu hình kiểm thử tự động](.github/workflows/test.yml) cho Linux (x86 và ARM), Windows và macOS; máy kiểm thử đó không có card NVIDIA nên phần card phải kiểm trên máy của bạn. **Chưa thử trên thiết bị biên thật** (Raspberry Pi, Jetson...). Máy ít RAM: dùng cách tính bản nén (`compressed`, tốn 1/4 RAM cho vector, chậm khoảng 4 lần).

## Dùng như thư viện

```python
from syngraph import ChainConfig, DurableStore

config = ChainConfig(relations=(("reasons", "consequences"),), threshold=0.75, hop_decay=0.8,
                     max_hops=4, beam=8, per_node_limit=8, max_results=20)
with DurableStore("data/store", config, dim=1024, k=16) as store:
    store.upsert("a", {"reasons": v1, "consequences": v2})   # vector float32 độ dài 1
    store.expand({"a": 1.0})                                 # duyệt nhiều bước
    store.search(v3, "consequences", limit=10)               # tìm theo vector
```

Kho rỗng mà có sẵn nhiều dữ liệu: `store.load(records)` (nhanh hơn thêm từng cái). Dữ liệu rất lớn: `store.load(records, approximate=Ivf(probes=8))` — nhanh hơn nhưng **gần đúng** (có thể sót cạnh).

**Ghi theo lô vào kho đang dùng:** `store.upsert_many([(key, vectors), ...])` thêm hoặc thay toàn bộ các trường của từng bản ghi, tính cạnh theo khối trên CPU hoặc card và ép nhật ký một lần cho cả lô. Mỗi khóa chỉ xuất hiện một lần trong lô; vector thiếu được đặt về 0 như ghi lẻ. Kiểm tra toàn lô trước khi ghi; lô rỗng không làm gì. Xem [hợp đồng và kiểm tra](docs/GHI_THEO_LO.md), [số đo](results/batch_write.md).

**Thuộc tính và lọc:** mỗi bản ghi có thể kèm tối đa 32 thuộc tính `{tên: giá trị}` (chuỗi ≤ 256 ký tự hoặc số nguyên; không nhận số thực vì so bằng trên số thực dễ sai): `store.upsert(key, vectors, attributes={"owner": "an"})`, `store.set_attributes(key, {...})`, `store.get_attributes(key)`. Ghi lại vector mà không truyền `attributes` thì giữ thuộc tính cũ; `{}` là xóa hết. Lọc: `search(..., where={"owner": "an", "loai": ["a", "b"]})` và `expand(..., where=...)`: các tên là VÀ, danh sách giá trị là HOẶC; dùng cùng `allowed_keys` thì phải thỏa cả hai. Thuộc tính được ghi vào nhật ký và bản chụp nên còn sau khi mở lại.

**Liên kết khai báo và đường đi:** ngoài cạnh "giống nhau" tự tính, có thể khai báo quan hệ có hướng, có loại, có trọng số (0 < w ≤ 1, mặc định 1): `store.link("a", "b", "gây_ra", 0.9)`, `store.link_many([...])` (một mục sai thì không ghi gì), `store.unlink(...)`, `store.links("a")`. Khai lại cùng (nguồn, đích, loại) là thay trọng số; xóa bản ghi thì liên kết của nó mất theo. `expand()` mặc định đi cả cạnh giống nhau lẫn mọi liên kết theo chiều xuôi; tùy chọn lúc hỏi: `links=["loại"]` (`[]` là bỏ qua liên kết), `direction="out"|"in"|"both"`, `relations=[("reasons", "consequences")]` (`[]` là bỏ cạnh giống nhau), `max_hops`, `min_strength`, `paths=True` (trả kèm đường đi từ hạt giống: từng bước qua quan hệ hay liên kết nào, mạnh bao nhiêu). Điểm = điểm hạt giống × tích (độ mạnh × `hop_decay`) trên đường; `per_node_limit` tính riêng cho từng loại liên kết.

**Lấy lại bản ghi:** `store.get(key)` trả vector và thuộc tính; `store.list_keys(after=khóa_cuối_trang_trước, limit=1000, where=...)` đi qua cả kho theo thứ tự khóa. Kho không giữ văn bản gốc: chuỗi dài hơn 256 ký tự phải để ở nơi khác, tra bằng khóa.

**Tìm gần đúng cho kho lớn:** `store.build_index("trường", Ivf())` rồi `store.search(v, "trường", 10, probes=8)`. Không truyền `probes` thì vẫn quét toàn bộ (chính xác); `probes` là số cụm được chấm — nhiều hơn thì sót ít hơn, chậm hơn. Kết quả gần đúng là tùy chọn lúc chạy, không lưu vào kho. Bản ghi mới/sửa sau khi dựng được chấm thêm nên không bị bỏ quên; sửa nhiều thì dựng lại. Chỉ mục chỉ nằm trong RAM: mở lại kho phải dựng lại (máy chủ tự dựng nếu cấu hình có `"search_index": {"fields": ["trường"], "probes": 8}`). Số đo ở 1 triệu bản ghi: [results/scale_1m.md](results/scale_1m.md).

**Nhiều câu hỏi một lần:** `store.search_many(vectors, field, limit)` cho kết quả giống hệt gọi `search()` từng câu; `fast=True` nhân cả lô một lần, nhanh ~10 lần nhưng độ giống lệch ~1e-7 (khóa và thứ tự vẫn giống) — chỉ là tùy chọn lúc chạy. `store.expand_many([hạt_giống, ...])` duyệt nhiều tập hạt giống, kết quả từng tập giống hệt `expand()`. Đo trong thư viện, `expand_many` **không** nhanh hơn vòng lặp (bảng cạnh đã nằm sẵn trong RAM); lợi ích là bớt số lần gọi qua mạng. Số đo: [search_many](results/search_many.json), [expand_many](results/expand_many.md).

**Sao lưu khi đang chạy:** `store.backup("thư_mục_mới")` chép ra một kho mở được ngay; ghi mới chờ trong lúc chép. Bản chép dở (bị ngắt giữa chừng) sẽ bị từ chối khi mở, không mở ra sai.

**Thuật toán riêng chạy trên card:** viết kernel SynBit (`Algorithm(mã)`) rồi `store.run(thuật_toán, số_luồng, tham_số, [Field("trường"), Live(), trạng_thái, mảng_numpy])`: chạy thẳng trên vector đang nằm sẵn trên card, có bộ nhớ nóng `store.hot_state(...)` giữ lại giữa các lần gọi (suy giảm theo thời gian, va chạm...). Cùng mã chạy trên CPU để đối chiếu từng bit. Xem [hợp đồng](docs/THUAT_TOAN_RIENG.md), [số đo](results/algorithm.md). Cần `SYNBIT_PATH`; kho nén (`CompressedCompute`) và MLX chưa hỗ trợ.

**Trước khi đo hay chạy thật trên máy có nhân mạnh + nhân yếu (Intel 12 trở lên, Apple M):** đặt `OPENBLAS_NUM_THREADS` bằng số nhân mạnh. Để mặc định (20 luồng) dựng bảng chậm hơn khoảng 15 lần trên máy thử. Máy chủ tự xin Windows đừng hạ tốc độ tiến trình. Số đo ở [results/scale.md](results/scale.md).

**Làm ấm:** máy chủ tự nạp trước dữ liệu lên card/bản nén lúc khởi động (`"warm": false` để tắt). Trên card, câu hỏi đầu từ 397 ms còn 0,8 ms, đổi lại khởi động chậm thêm khoảng 1 giây ở 20.000 bản ghi. Thư viện: `store.warm()`. Số đo: [results/warm.md](results/warm.md).

**Chọn đường tính:** `cpu` (chuẩn, nhanh nhất khi RAM đủ), `compressed` (tốn 1/4 RAM nhưng chậm hơn khoảng 4 lần), `cuda` (card NVIDIA qua Synbit), `mlx` (Mac; chưa chạy thử trên Mac thật).

## Chạy máy chủ

```
set FUZZYGRAPH_TOKEN=<chuỗi bí mật>          (Mac/Linux: export ...)
.venv\Scripts\python -m server.app duong\dan\config.json
```

Sao chép `server/config.example.json` rồi sửa; đường dẫn `data` tính từ thư mục chứa tệp cấu hình. `compute`: `cpu`, `compressed`, `cuda` hoặc `mlx`.

| Gọi | Thân (JSON) | Việc |
|---|---|---|
| `GET /health` | | số bản ghi; máy dự phòng thêm tình trạng sao chép |
| `GET /records/<khóa>` | | lấy lại vector và thuộc tính |
| `GET /records/<khóa>/links` | | liên kết đi ra và đi vào |
| `POST /records/list` | `{"after"?, "limit"?, "where"?, "allowed_keys"?}` | một trang khóa (≤ 10.000); trả `{"keys", "next"}` |
| `POST /links` | `{"links": [{"source", "target", "type", "weight"?}]}` | khai báo liên kết |
| `DELETE /links` | `{"source", "target", "type"}` | bỏ liên kết |
| `POST /index` | `{"field"}` | dựng (lại) chỉ mục tìm gần đúng |
| `POST /promote` | | nâng máy dự phòng thành máy chính |
| `PUT /records/<khóa>` | `{"vectors": {"trường": [...]}, "attributes"?: {...}}` | thêm hoặc thay |
| `POST /records/batch` | `{"records": [{"key": "...", "vectors": {"trường": [...]}, "attributes"?: {...}}]}` | thêm/sửa theo lô; trả `{"stored": số bản ghi}` |
| `GET /records/<khóa>/attributes` | | đọc thuộc tính |
| `PUT /records/<khóa>/attributes` | `{"attributes": {...}}` | thay thuộc tính, không đụng vector |
| `DELETE /records/<khóa>` | | xóa |
| `POST /search` | `{"field", "vector", "limit", "min_score"?, "allowed_keys"?, "where"?, "probes"?}` | tìm theo vector (`probes`: gần đúng) |
| `POST /search/batch` | `{"field", "vectors": [[...], ...], "limit", "min_score"?, "allowed_keys"?, "where"?, "fast"?, "probes"?}` | nhiều câu một lần |
| `POST /expand` | `{"seeds": {khóa: điểm}, "allowed_keys"?, "where"?, "paths"?, "links"?, "direction"?, "relations"?, "max_hops"?, "min_strength"?}` | duyệt nhiều bước |
| `POST /expand/batch` | `{"seed_sets": [{khóa: điểm}, ...], ...như /expand}` | duyệt nhiều tập hạt giống |
| `POST /checkpoint` | | ghi bản chụp ngay |
| `POST /backup` | `{"name": "tên thư mục"}` | sao lưu khi đang chạy vào `backup_dir` |

Khóa có dấu `/` phải mã hóa (`%2F`) trong đường dẫn, nếu không `/<khóa>/attributes` bị hiểu là đọc thuộc tính. Sao lưu qua HTTP chỉ bật khi cấu hình có `"backup_dir"` (đường dẫn tính từ thư mục chứa tệp cấu hình); `name` là tên một thư mục con mới, không được chứa `/ \ :`, không ghi đè bản đã có.

Mọi yêu cầu kèm `Authorization: Bearer <mã>`. Không đặt mã nào thì máy chủ chỉ chịu nghe trên máy này (và ai gọi cũng là quản trị). **Không có HTTPS**: mở ra mạng thì đặt sau một cổng HTTPS.

### Phân quyền

`FUZZYGRAPH_TOKEN` là mã quản trị, không giới hạn. Thêm người dùng khác trong cấu hình; mỗi người một biến môi trường chứa mã (mã không nằm trong tệp cấu hình):

```json
"users": [{"token_env": "MA_BAO_CAO", "role": "read"},
          {"token_env": "MA_NHOM_A", "role": "write", "where": {"nhom": "a"}}]
```

| Vai | Được làm |
|---|---|
| `read` | xem, tìm, duyệt |
| `write` | thêm quyền ghi, xóa, liên kết |
| `admin` | thêm quyền chỉ mục, ghi bản chụp, sao lưu, sao chép, nâng máy |

`where` giới hạn người đó trong các bản ghi có thuộc tính khớp, do **máy chủ** ép: bản ghi ngoài phạm vi trả về như không tồn tại, không lộ qua tìm, duyệt, đường đi hay liên kết (duyệt cũng không đi xuyên qua nó); ghi vào ngoài phạm vi hoặc đổi thuộc tính để đẩy bản ghi ra ngoài bị từ chối, cả lô không ghi gì. Người gọi chỉ thu hẹp thêm được (`allowed_keys`, `where`). Cấu hình sai (thiếu biến môi trường, hai người trùng mã, vai lạ, `where` rỗng) thì máy chủ không khởi động. Giới hạn: tên khóa là chung cho cả kho, nên người bị giới hạn thử ghi đè một khóa đã có ở nhóm khác sẽ bị từ chối và do đó biết khóa ấy tồn tại; đổi mã phải khởi động lại; chưa có nhật ký truy cập riêng theo người.

### Máy dự phòng

Trên máy thứ hai, dùng cùng `dim`, `k` và cấu hình quan hệ, thư mục `data` để trống, thêm:

```json
"primary": {"url": "http://may-chinh:8765", "token_env": "MA_MAY_CHINH", "poll_seconds": 1}
```

`MA_MAY_CHINH` chứa một mã quản trị của máy chính. Lần đầu máy này chép cả kho về (ghi ở máy chính chờ trong lúc nó chụp bản sao), sau đó cứ mỗi `poll_seconds` giây kéo các thao tác mới. Nó chỉ cho đọc; `GET /health` cho biết `replication.state`:

- `following`: đang theo kịp. `unreachable`: không gọi được máy chính, vẫn đọc được và tự thử lại.
- `behind`: tụt quá xa so với phần máy chính còn giữ (`replica_buffer_bytes`, mặc định 64 MB trong RAM, phải lớn hơn lô ghi lớn nhất; 0 là chỉ chép được bản đầu); `diverged`: hai bên lệch lịch sử; `failed`: lỗi khi áp thay đổi (xem log; nếu kho dự phòng đã hỏng thì `/health` trả 503 và `POST /promote` bị từ chối, phải khởi động lại). Cả ba đều **dừng kéo và không tự xóa gì**: muốn chép lại thì làm trống thư mục `data` rồi khởi động lại.

Máy chính hỏng: gọi `POST /promote` trên máy dự phòng để nó nhận ghi, rồi bỏ `primary` khỏi cấu hình (để nguyên thì lần khởi động sau máy từ chối chạy, tránh ghi đè dữ liệu mới). Giới hạn: sao chép **không đồng bộ** — máy chính chết đột ngột thì có thể mất vài giây cuối; chuyển máy làm bằng tay; máy chính cũ sống lại mà vẫn nhận ghi thì hai bên tách đôi, phải tắt nó trước. Phần đã chép sang giống máy chính từng bit, kể cả thứ tự khi hai kết quả bằng điểm (đã kiểm trên cùng một máy, tính bằng CPU; hai máy khác phần cứng hoặc khác cách tính thì chưa kiểm).

## Đảm bảo và giới hạn

- Thao tác đã trả lời thành công thì còn lại sau khi tiến trình bị giết (đã thử bằng cách giết tiến trình thật). Mất điện: đã **mô phỏng** hậu quả (nhật ký bị cắt ở bất kỳ byte nào của bản ghi cuối, đuôi nhật ký toàn số 0, trang tệp vector chưa xuống đĩa bị mất hoặc thành rác, bản chụp dở, mất điện lặp lại nhiều lần khi đang phục hồi) và kho mở lại đúng; **chưa thử rút điện thật** trên ổ thật.
- Mỗi dòng vector có mã kiểm (CRC32) lưu trong bản chụp; mở lại thấy dòng đang dùng bị đổi dù một bit thì báo lỗi rõ trường và dòng. Kho tạo trước khi có mã kiểm vẫn mở được; mã kiểm có từ bản chụp kế tiếp.
- Một thư mục chỉ một tiến trình mở. Sao lưu khi đang chạy bằng `backup()` hoặc `POST /backup`; muốn có máy chạy song song thì xem "Máy dự phòng".
- Kho đã có liên kết khai báo: mã cũ không đọc được nhật ký chứa liên kết, và mở bản chụp rồi chụp lại bằng mã cũ sẽ **làm mất liên kết**.
- Trên Windows, trình quét nền đôi khi giữ tệp trong chốc lát làm việc thay tệp bản chụp thất bại; kho thử lại tối đa ~1 giây rồi mới báo lỗi thật.
- Gặp tệp hỏng thì dừng và báo lỗi, không tự bỏ dữ liệu.
- Kho có thuộc tính dùng thêm hai loại bản ghi nhật ký; mã cũ (trước 2026-12-14) không đọc được kho đã ghi thuộc tính. Kho cũ mở bằng mã mới bình thường.
- Bảng cạnh và khóa vẫn nằm trong RAM; chỉ vector nằm trên đĩa.
- Dựng bảng gần đúng (`Ivf`) có thể **sót cạnh**: 100.000 bản ghi, probes=8, sót 7-14% (dữ liệu nhân tạo); nhanh 3,4 lần so với chính xác. Không sinh cạnh sai, chỉ thiếu.
- Mac: đường MLX qua bài kiểm tra chỉ chạy bằng CPU trên Windows; **tốc độ trên GPU Mac chưa đo**. Đường Vulkan của Synbit không dùng được trên Mac (MoltenVK không đảm bảo làm tròn float32 như chuẩn đòi hỏi).
- `upsert_many` ghi cả lô thành một bản ghi nhật ký: chết trước khi trả lời thì lô còn đủ hoặc mất cả. `link_many` thì **không**: có thể còn lại một phần đầu lô. Mã cũ không đọc được nhật ký kiểu mới (lô, kèm số dòng); mã mới đọc được nhật ký cũ. Người đọc khác không thấy giữa lô. Chưa tự gom các yêu cầu ghi lẻ; ứng dụng gửi lô chủ động, HTTP vẫn chịu giới hạn kích thước thân yêu cầu.

**Chép qua lại card ↔ CPU** (đo ở `results/transfer.md`): với một câu hỏi lẻ, chép chỉ chiếm ≤ 6% thời gian. Với lô lớn, bước chọn trên CPU mới là phần chậm nhất, nên card nay tự lọc mục đạt ngưỡng khi dựng bảng theo lô (nhanh gấp 3–5 lần; hàng có quá nhiều mục đạt ngưỡng tự quay về đường đầy đủ).

**So với Redis** (đo ở `results/redis.md`): đi 2 bước trên quan hệ mờ, 20k bản ghi: synGraph 0,12 ms, Redis HNSW 29 ms (riêng máy chủ), Redis chính xác 173 ms; cùng kết quả. Lợi thế đến từ việc tính sẵn quan hệ; một câu tìm giống nhau đơn lẻ thì Redis HNSW cũng nhanh. Chưa so với Neo4j.

## Phần chưa làm (tạo khi có mã, không dựng trước)

Sao chép đồng bộ và tự chuyển máy, chia dữ liệu ra nhiều máy (một kho vẫn phải vừa một máy), lưu chỉ mục tìm gần đúng xuống đĩa, giữ văn bản gốc dài trong kho, bảng cạnh trên đĩa (đã đo ổ đĩa để chuẩn bị: đọc song song nhanh 5–7 lần đọc lần lượt, xem [results/disk_read.md](results/disk_read.md)), tự gom yêu cầu ghi lẻ thành lô, đoạn bất biến, lõi Rust, thử rút điện thật. Tiến độ theo [lộ trình](docs/LO_TRINH.md).

Synbit là dự án riêng. Phần GPU NVIDIA gọi nó qua đường dẫn cấu hình, không chép mã.

## Giấy phép

[MIT](LICENSE): dùng, sửa và phân phối lại tự do, kể cả cho mục đích thương mại.
