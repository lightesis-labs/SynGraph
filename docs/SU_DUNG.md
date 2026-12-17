# Hướng dẫn sử dụng synGraph

Chưa chắc synGraph có hợp bài toán của bạn? Xem [dùng được vào việc gì](../README.md#dùng-được-vào-việc-gì), [so với các hệ khác](../README.md#so-với-các-hệ-khác) và [khi nào không nên dùng](../README.md#khi-nào-không-nên-dùng) trước.

| Bạn đang ở đâu? | Đi thẳng tới |
|---|---|
| Muốn xem synGraph trả kết quả gì | [Chạy ví dụ đầu tiên](#chạy-ví-dụ-đầu-tiên) |
| Đã có văn bản, vector hoặc liên kết | [Chuẩn bị dữ liệu](#chuẩn-bị-dữ-liệu) · [Nạp và cập nhật dữ liệu](#nạp-và-cập-nhật-dữ-liệu) |
| Đã nạp kho và muốn truy vấn | [Chọn cách hỏi](#chọn-cách-hỏi) |
| Muốn gọi từ ứng dụng khác | [Chạy máy chủ](#chạy-máy-chủ) · [Tham chiếu HTTP](#tham-chiếu-http) |
| Muốn phục vụ nhiều người hoặc bảo vệ dữ liệu | [Phân quyền](#phân-quyền) · [Đọc đồ thị khi nhiều người hỏi](#đọc-đồ-thị-khi-nhiều-người-hỏi) · [Sao lưu và khôi phục](#đảm-bảo-và-giới-hạn) |

## Chạy ví dụ đầu tiên

Cài bằng Python 3.11 trở lên theo trang [Bắt đầu](../README.md#bắt-đầu-trong-1-phút). Đoạn mã dưới đây chạy trên CPU, dùng kho tạm và không cần mô hình tạo vector. Hai bản ghi chỉ nối được khi vector **hệ quả của bản ghi trước** khớp vector **lý do của bản ghi sau**.

```python
from tempfile import TemporaryDirectory

import numpy as np

from syngraph import ChainConfig, DurableStore

storm, flood, road_closed, late_delivery = np.eye(4, dtype=np.float32)
config = ChainConfig(
    relations=(("consequence", "reason"),),
    threshold=0.75,
    hop_decay=0.8,
    max_hops=2,
    beam=8,
    per_node_limit=8,
    max_results=10,
)

with TemporaryDirectory() as folder:
    with DurableStore(folder, config, dim=4, k=8) as store:
        store.upsert_many([
            ("rain", {"reason": storm, "consequence": flood}),
            ("flood", {"reason": flood, "consequence": road_closed}),
            ("detour", {"reason": road_closed, "consequence": late_delivery}),
        ])
        for key, score, steps in store.expand({"rain": 1.0}, paths=True):
            route = ["rain"] + [step["to"] for step in steps]
            print(key, f"{score:.2f}", " -> ".join(route))
```

Bạn sẽ thấy bản ghi `flood` với điểm `0.80` và `detour` với điểm `0.64`, kèm đường đi từ `rain`. Hãy thử đổi `max_hops=1` để chỉ lấy kết quả cách một bước.

## Chuẩn bị dữ liệu

| Bạn có gì? | Cần đưa vào kho |
|---|---|
| Văn bản muốn tìm theo nghĩa | Dùng một mô hình bên ngoài để tạo vector. Các trường cần so sánh phải dùng cùng mô hình và số chiều. Truyền vector `float32` đã chuẩn hóa về độ dài 1 và đặt `dim` bằng số chiều. Muốn tìm theo từ khóa hoặc đọc lại văn bản, gắn thêm bằng `set_text`. |
| Các quan hệ đã biết | Tạo bản ghi cho hai đầu và dùng `link(nguồn, đích, loại, trọng_số)`. Khi gọi `expand`, truyền `relations=[]` để chỉ đi theo liên kết bạn khai báo. [Ví dụ đồ thị tri thức](../examples/knowledge_graph.py). |
| Các trường có thể dùng để suy ra quan hệ | Khai báo từng cặp `(trường nguồn, trường đích)`. Từ ví dụ trên, `("consequence", "reason")` tìm những bản ghi có lý do giống hệ quả của bản ghi đang xét. |
| Thuộc tính để lọc hoặc giới hạn truy cập | Gắn các trường như nhóm, dự án hoặc chủ sở hữu qua `attributes`. Dùng `where` khi truy vấn và cấu hình [phân quyền](#phân-quyền) khi cần máy chủ áp dụng phạm vi bắt buộc. |

Với liên kết tự tính, hãy thử trên một nhóm nhỏ có các cặp đúng và sai mà bạn đã kiểm tra. Cạnh sai nhiều thì tăng `threshold` hoặc xem lại cặp trường và chất lượng vector. Nếu thiếu liên kết đã biết, xem điểm tương đồng của cặp đó và kiểm tra `k`, số láng giềng mạnh nhất giữ lại cho mỗi bản ghi và mỗi quan hệ. Với tuyến do người dùng xác nhận, dùng liên kết khai báo.

## Chọn cách hỏi

| Bạn muốn biết | Python | HTTP |
|---|---|---|
| Bản ghi nào giống câu hỏi nhất? | `search(vector, field, limit)` | `POST /search` |
| Từ bản ghi đã biết, có thể đi tới đâu và qua liên kết nào? | `expand({khóa: 1.0}, paths=True)` | `POST /expand` |
| Có đường nào nối hai bản ghi bằng ít bước nhất? | `shortest_path(nguồn, đích)` | `POST /graph/path` |
| Tìm theo nghĩa rồi đi từ kết quả qua các liên kết để tìm thêm? | `retrieve(vector, field, limit)` | `POST /search/graph` |
| Kết hợp tìm theo nghĩa với từ khóa hoặc nhiều vector cho một bản ghi? | `hybrid_search(...)` | `POST /search/hybrid` |

`expand` xếp hạng theo tích của điểm ban đầu, độ mạnh liên kết và hệ số giảm ở mỗi bước. `shortest_path` ưu tiên số bước ít nhất. Nếu các nhánh nở quá rộng, bắt đầu với `max_hops` nhỏ, chọn loại cạnh và giới hạn số nhánh giữ lại bằng `beam`. Việc hạ các giới hạn có thể làm mất kết quả ở nhánh đã bỏ. Nếu cần đường đi giữa hai điểm đã biết, dùng `shortest_path` với giới hạn `max_depth` phù hợp.

Nếu không thấy kết quả mong đợi, thử đi một bước với `paths=True`. Kiểm tra chiều cạnh, loại quan hệ, ngưỡng và bộ lọc. Nếu đường đúng ở từng bước nhưng mất khi duyệt tiếp, kiểm tra `max_hops`, `beam` và `per_node_limit`.

<details>
<summary>Tùy chọn truy vấn và phân tích đồ thị</summary>


**Liên kết khai báo và đường đi:** ngoài cạnh "giống nhau" tự tính, có thể khai báo quan hệ có hướng, có loại, có trọng số (0 < w ≤ 1, mặc định 1): `store.link("a", "b", "gây_ra", 0.9)`, `store.link_many([...])` (một mục sai thì không ghi gì), `store.unlink(...)`, `store.links("a")`. Khai lại cùng (nguồn, đích, loại) là thay trọng số; xóa bản ghi thì liên kết của nó mất theo. `expand()` mặc định đi cả cạnh giống nhau lẫn mọi liên kết theo chiều xuôi; tùy chọn lúc hỏi: `links=["loại"]` (`[]` là bỏ qua liên kết), `direction="out"|"in"|"both"`, `relations=[("reasons", "consequences")]` (`[]` là bỏ cạnh giống nhau), `max_hops`, `min_strength`, `paths=True` (trả kèm đường đi từ hạt giống: từng bước qua quan hệ hay liên kết nào, mạnh bao nhiêu). Điểm = điểm hạt giống × tích (độ mạnh × `hop_decay`) trên đường; `per_node_limit` tính riêng cho từng loại liên kết.

**Tìm vector rồi đi tiếp trên đồ thị, một lời gọi:** `store.retrieve(vector, "trường", 10)` lấy `seeds` bản ghi giống câu hỏi nhất (mặc định 10), duyệt tiếp từ chúng theo liên kết, rồi xếp hạng lại cả hai nhóm theo độ giống và điểm đường đi (RRF, chỉnh bằng `vector_weight`, `graph_weight`, `diversity`); nhận cả tùy chọn của `expand` (`max_hops`, `links`, `paths`...). `store.retrieve_many(vectors, "trường", 10)` cho nhiều câu một lần. Trên card, ba bước đầu chạy liền nhau mà danh sách trung gian không về CPU; kết quả giống hệt từng bit so với ghép tay. Một câu lẻ vẫn ghép từng bước (nhanh hơn chút); máy chủ gom các câu `/search/graph` đang chờ có cùng tùy chọn thành một lô. Số đo: [retrieve.md](../results/retrieve.md).

### Tìm kết hợp từ khóa và vector

**Tìm lai (nghĩa + từ khóa + bớt trùng ý):** gắn văn bản bằng `store.set_text("a", "nội dung...")` hoặc `set_texts([(khóa, văn_bản), ...])` (tối đa 1 triệu ký tự mỗi bản ghi; `None` hoặc `""` là gỡ; `get()` trả lại). Tìm: `store.hybrid_search(10, vectors={"reasons": v}, text="câu hỏi", diversity=0.3)`. Mỗi nguồn lấy `candidates` mục (mặc định 5×`limit`, tối thiểu 50) rồi gộp theo thứ hạng (RRF); `weights`, `text_weight`, `parts_weight` chỉnh tỷ trọng. `diversity` từ 0 đến 1: càng cao càng tránh kết quả gần giống nhau (đo trên trường `diversity_field`). `where`, `allowed_keys` áp cho mọi nguồn, và thống kê từ khóa cũng chỉ tính trong phạm vi đó. Điểm trả về là điểm gộp, không phải độ giống. Phần từ khóa tách từ theo Unicode, không theo từ điển ngôn ngữ nào (Hán, Nhật, Thái cắt cặp ký tự); chỉ mục nằm trong RAM.

**Nhiều vector mỗi bản ghi (kiểu ColBERT):** `store.set_parts("a", ma_trận)` (mỗi dòng một vector float32 độ dài 1, tối đa 8.192 dòng; `None` hoặc `[]` là gỡ; cả kho chung một số chiều, có thể khác `dim`), `set_parts_many`, `get_parts`. `store.search_parts(vector_câu_hỏi, 10, where=...)`: điểm một bản ghi = tổng, theo từng vector câu hỏi, của độ giống lớn nhất với một vector của bản ghi. Dùng được làm một nguồn của `hybrid_search(parts=...)`. Kho bền lưu các vector này ở tệp riêng `vectors/parts_<n>.f32`, có mã kiểm từng bản ghi, có trong bản sao lưu và máy dự phòng. Số đo: [results/ai_ops.md](../results/ai_ops.md).

### Phân tích nhóm và nút quan trọng

**Chia nhóm:** `store.communities(limit=10, sample=5, resolution=1.0)` chia bản ghi thành các nhóm liên kết chặt (Louvain) trên cạnh giống nhau và liên kết khai báo; chọn cạnh bằng `relations=`, `links=`, `min_strength=`, phạm vi bằng `where=`/`allowed_keys=`. Trả về số nhóm, modularity, và `limit` nhóm lớn nhất kèm `sample` khóa tiêu biểu (`sample=None`: mọi thành viên). `resolution` lớn hơn 1 cho nhóm nhỏ hơn. Mỗi lần gọi tính lại từ đầu, không lưu; 1 triệu nút (8,6 triệu cạnh) mất khoảng 5,3 s trên card (CPU 76 s), xem [ai_ops.md](../results/ai_ops.md). Kết quả hai đường giống hệt.

**Thuật toán đồ thị có sẵn (PageRank, đường ngắn nhất, thành phần liên thông):** `store.pagerank(limit=10, damping=0.85, iterations=50, tolerance=1e-6, personalize=None)`, `store.shortest_path(nguồn, đích, max_depth=...)`, `store.components(limit=10)`, `store.graph_info()`. Chạy trên cạnh "giống nhau" đã tính sẵn và/hoặc liên kết khai báo, chọn bằng `relations=`, `links=`, `direction=`, `min_strength=` như `expand()`; phạm vi `allowed_keys`/`where` ẩn cả nút lẫn cạnh ngoài phạm vi. Trên card (`GpuCompute`) tự chạy bằng kernel (mặc định), nơi khác dùng NumPy; ép bằng `engine="numpy"|"kernel"`. Kết quả nguyên (khoảng cách, nhãn) giống hệt giữa hai đường, PageRank lệch ~1e-11. 1 triệu nút: PageRank 20 vòng 6,5 s (CPU) → 0,7 s (card). Số đo và cách chạy lại: [results/graph.md](../results/graph.md).

**Nhiều xung PageRank cùng lúc và lớp năng lượng:** `store.pagerank_many(limit, personalizations=[{khóa: điểm}, ...], split_hubs=None)` tính nhiều bộ hạt giống trong một lần (bảng cạnh đọc một lần; mỗi cột dừng riêng; trả về danh sách kết quả). Vòng lặp chạy hẳn trên card, máy chủ chỉ đọc cờ dừng mỗi 4 vòng. `split_hubs=N` (tùy chọn) chia cạnh của nút có hơn N cạnh vào cho nhiều luồng: nhanh hơn ~17% ở 1 triệu nút có hub, nhưng đổi thứ tự cộng nên lệch ~1e-5. Lưu ý: kết quả PageRank mặc định nay lệch bit cuối so với bản cũ (cộng theo khối trên card), nhưng card và CPU-SynBit vẫn giống từng bit. `Energy(store, decay=0.9, gain=1.0)` (`from syngraph import Energy`): `inject({khóa: năng lượng})`, `step(n)`, `top()`, `gradient()` (độ biến thiên), `touches()` (số lần chạm), `active()`; dùng số nguyên cố định nên kéo/đẩy/NumPy cho cùng từng bit; năng lượng dưới ~1/4096 biến mất. Số đo: [results/pulse_energy.md](../results/pulse_energy.md).

**Trọng số học được:** `store.reinforce([(nguồn, đích, loại, tín hiệu)], evidence, rate=0.1)` nhân trọng số liên kết khai báo với một hệ số trong [0,25; 4] (trọng số dùng = `min(1, khai báo × hệ số)`), chỉ khi có `evidence` không rỗng; `decay_learned(tỉ_lệ)` kéo mọi hệ số về 1; `rollback_learned(phiên_bản)` quay lui (giữ 64 phiên bản gần nhất); `learned_info()`. `links()`, `expand()`, PageRank, chia nhóm đều dùng trọng số đang áp. Kết quả trên mọi máy vẫn giống từng bit. Chưa chứng minh câu trả lời tốt hơn; chỉ liên kết khai báo có hệ số. Chi tiết: [learned_weights.md](../results/learned_weights.md).

</details>

## Nạp và cập nhật dữ liệu

- **Kho rỗng, có sẵn dữ liệu.** Dùng `store.load(records)`. Bắt đầu với cách chính xác. Nếu thời gian nạp quá dài và có thể chấp nhận thiếu cạnh, thử `store.load(records, approximate=Ivf(probes=8))` và đối chiếu trên một tập nhỏ.
- **Kho đang có dữ liệu.** Dùng `upsert` để thay một bản ghi hoặc `upsert_many` để ghi theo lô. Chọn thư mục của riêng ứng dụng khi mở `DurableStore` để dữ liệu còn sau khi thoát.

**Ghi theo lô vào kho đang dùng:** `store.upsert_many([(key, vectors), ...])` thêm hoặc thay toàn bộ các trường của từng bản ghi, tính cạnh theo khối trên CPU hoặc card và ép nhật ký một lần cho cả lô. Mỗi khóa chỉ xuất hiện một lần trong lô; vector thiếu được đặt về 0 như ghi lẻ. Kiểm tra toàn lô trước khi ghi; lô rỗng không làm gì. Xem [hợp đồng và kiểm tra](GHI_THEO_LO.md), [số đo](../results/batch_write.md).

**Thuộc tính và lọc:** mỗi bản ghi có thể kèm tối đa 32 thuộc tính `{tên: giá trị}` (chuỗi ≤ 256 ký tự hoặc số nguyên; không nhận số thực vì so bằng trên số thực dễ sai): `store.upsert(key, vectors, attributes={"owner": "an"})`, `store.set_attributes(key, {...})`, `store.get_attributes(key)`. Ghi lại vector mà không truyền `attributes` thì giữ thuộc tính cũ; `{}` là xóa hết. Lọc: `search(..., where={"owner": "an", "loai": ["a", "b"]})` và `expand(..., where=...)`: các tên là VÀ, danh sách giá trị là HOẶC; dùng cùng `allowed_keys` thì phải thỏa cả hai. Thuộc tính được ghi vào nhật ký và bản chụp nên còn sau khi mở lại.

**Lấy lại bản ghi:** `store.get(key)` trả vector và thuộc tính; `store.list_keys(after=khóa_cuối_trang_trước, limit=1000, where=...)` đi qua cả kho theo thứ tự khóa. Thuộc tính chỉ giữ chuỗi ngắn (≤ 256 ký tự); văn bản dài thì gắn bằng `set_text` (xem dưới).

## Chọn CPU hay GPU

Bắt đầu với `cpu` để xem truy vấn nào thực sự chậm với dữ liệu của bạn. Dùng `compressed` nếu RAM dành cho vector bị hạn chế. Thử `cuda` (NVIDIA, qua SynBit) nếu thường xuyên tìm trên nhiều vector, ghi lô lớn hoặc duyệt một câu có nhiều nhánh. `mlx` là lựa chọn cho máy Mac, hiệu năng trên GPU Mac chưa đo.

![Thời gian thêm một bản ghi trên CPU và GPU. Ở 20.000 dòng là 21,3 và 5,8 ms. Ở 100.000 dòng là 79,2 và 9,2 ms.](images/write-cpu-gpu.png)

Hình so trung vị 30 lần ghi lẻ trên dữ liệu thử, dùng i5-13600K và RTX 4070. Với tải nhiều người và có cả ghi lẫn đọc, đo thời gian chờ và độ trễ của từng loại yêu cầu. [Phép đo ghi](../results/gpu.md) · [Phép đo tải hỗn hợp](../results/tail_latency.md).

<details>
<summary>Tìm nhanh trên kho lớn và xử lý tải lớn</summary>

### Tìm nhanh hơn trên kho lớn

![Cùng độ trúng 99,15%, đọc vector liền theo cụm mất 4,26 ms mỗi câu so với 8,77 ms khi đọc rải trên cùng card.](images/search-layout.png)

Các ô sáng minh họa vùng dữ liệu phải đọc khi tìm gần đúng. Hai cách cùng chấm 96 cụm cho mỗi câu trong phép đo trên 1 triệu bản ghi với RTX 4070. Hãy đo độ trúng và thời gian trên câu hỏi thật của bạn trước khi chọn số cụm. [Điều kiện đo](../results/compare_1m.md).

**Tìm gần đúng cho kho lớn:** `store.build_index("trường", Ivf())` rồi `store.search(v, "trường", 10, probes=8)`. Không truyền `probes` thì vẫn quét toàn bộ (chính xác); `probes` là số cụm được chấm — nhiều hơn thì sót ít hơn, chậm hơn. Kết quả gần đúng là tùy chọn lúc chạy, không lưu vào kho. Bản ghi mới/sửa sau khi dựng được chấm thêm nên không bị bỏ quên; sửa nhiều thì dựng lại. Kho bền **lưu chỉ mục vào bản chụp** (`build_index` tự chụp sau khi dựng), nên mở lại không phải dựng lại; máy chủ chỉ dựng khi cấu hình `"search_index": {"fields": ["trường"], "probes": 8}` đổi so với chỉ mục đã lưu (`ensure_index`). Kho chỉ nằm trong RAM thì chưa lưu. **Lọc hẹp:** thêm `selective=True` vào `search`/`search_many` (máy chủ: `"selective": true`): khi bộ lọc (`where`, `allowed_keys`) giữ từ 1/64 số dòng trở xuống thì chỉ chấm đúng các dòng được giữ, nhanh 2–7 lần ([results/selective.md](../results/selective.md)). Phép nhân gom dòng làm tròn khác quét toàn bộ ở bit cuối (khóa và thứ tự vẫn giống) nên đây là tùy chọn lúc chạy, không phải mặc định; không dùng chung với `probes` hay `fast`. **Thêm/sửa gần đúng:** `Ivf(update_probes=4)` đặt trên chỉ mục của mọi trường tham gia quan hệ thì mỗi lần `upsert` chỉ chấm vài cụm gần nhất thay vì quét cả kho; danh sách cạnh có thể **sót** mục ([results/incremental.md](../results/incremental.md)). Cài đặt này nằm trong chỉ mục (có trong bản chụp) để chạy lại nhật ký ra đúng bảng cạnh cũ; máy dự phòng phải dùng cùng cài đặt. `upsert_many` (theo lô) vẫn luôn chính xác. Số đo ở 1 triệu bản ghi: [results/scale_1m.md](../results/scale_1m.md).

**Vector lớn hơn bộ nhớ card:** `GpuCompute(vector_bytes=None, vector_share=0.6, stream_bytes=128 << 20)`. Trường vector vượt ngân sách (mặc định 60% bộ nhớ card còn trống) được giữ trên card dưới dạng **bản nén int8** (1/4 dung lượng): card tính chặn trên của điểm, máy chủ tính lại chính xác vài chục bản ghi đầu, kết quả giống hệt từng bit với khi nằm sẵn. 1 triệu × 384: một câu 262 ms (chép từng khối) → 8 ms (để nguyên float32 nằm sẵn: 4,3 ms). Bật mặc định; `compute.compressed_search = False` để tắt khi so sánh. Bản nén cũng không vừa thì mới chuyển từng khối 128 MB lên card (chậm hơn CPU thuần ở 500.000 × 384: 164 ms một câu, so 38 ms). Xem [card_codes.md](../results/card_codes.md), [stream.md](../results/stream.md). Thuật toán riêng (`run`) không chạy được trên trường quá lớn (báo lỗi rõ). Xem [results/stream.md](../results/stream.md).

### Tăng tốc khi có nhiều câu hoặc một câu rất lớn

**Nhiều câu hỏi một lần:** `store.search_many(vectors, field, limit)` cho kết quả giống hệt gọi `search()` từng câu; `fast=True` nhân cả lô một lần, nhanh ~10 lần nhưng độ giống lệch ~1e-7 (khóa và thứ tự vẫn giống) — chỉ là tùy chọn lúc chạy. `store.expand_many([hạt_giống, ...])` duyệt nhiều tập hạt giống, kết quả từng tập giống hệt `expand()`. Đo trong thư viện, `expand_many` **không** nhanh hơn vòng lặp (bảng cạnh đã nằm sẵn trong RAM); lợi ích là bớt số lần gọi qua mạng. Số đo: [search_many](../results/search_many.json), [expand_many](../results/expand_many.md).

**Nhiều câu tìm lai / MaxSim một lần:** `store.hybrid_search_many([{"vectors": ..., "text": ..., "parts": ...}, ...], limit, **tùy_chọn_chung)` và `store.search_parts_many([ma_trận_câu_hỏi, ...], limit, where=...)` cho kết quả từng câu giống hệt từng bit gọi riêng. Trên card, 64 câu tìm lai ở 100.000 bản ghi: 216 → 89 ms. Máy chủ tự gom các câu `/search/hybrid`, `/search/parts` đang chờ có cùng tùy chọn và bộ lọc (không đợi thêm, chỉ gom những câu đã xếp hàng sẵn). Số đo: [ai_ops.md](../results/ai_ops.md).

**Câu duyệt lớn trên card:** dùng `GpuCompute` thì câu nào có thể nở ra nhiều nhánh (nhiều hạt giống, `beam` rộng, nhiều bước) tự được chia cho hàng triệu luồng và dừng sớm khi các nhánh còn lại không thể lọt vào kết quả; `expand()` không phải đổi gì, kết quả giống hệt CPU. Đo ở 200.000 bản ghi: câu 2,4 giây trên CPU còn 5 ms. Câu nhỏ vẫn chạy CPU. Số đo và giới hạn: [card_front.md](../results/card_front.md).

**Làm ấm:** máy chủ tự nạp trước dữ liệu lên card/bản nén lúc khởi động (`"warm": false` để tắt). Trên card, câu hỏi đầu từ 397 ms còn 0,8 ms, đổi lại khởi động chậm thêm khoảng 1 giây ở 20.000 bản ghi. Thư viện: `store.warm(prefetch=True, graph=False, threads=4)`: `prefetch` đọc trước vector nằm trên đĩa vào bộ nhớ đệm của hệ điều hành bằng nhiều luồng song song (đọc song song nhanh 5–7 lần đọc lần lượt, xem [disk_read.md](../results/disk_read.md); lợi ích trên đĩa nguội **chưa đo**, xem [warm.md](../results/warm.md)); `graph=True` dựng sẵn chỉ mục đồ thị cho PageRank/đường đi/thành phần. Số đo: [results/warm.md](../results/warm.md).

**Trước khi đo hay chạy thật trên máy có nhân mạnh + nhân yếu (Intel 12 trở lên, Apple M):** đặt `OPENBLAS_NUM_THREADS` bằng số nhân mạnh. Để mặc định (20 luồng) dựng bảng chậm hơn khoảng 15 lần trên máy thử. Máy chủ tự xin Windows đừng hạ tốc độ tiến trình. Số đo ở [results/scale.md](../results/scale.md).

**Thuật toán riêng chạy trên card:** viết kernel SynBit (`Algorithm(mã)`) rồi `store.run(thuật_toán, số_luồng, tham_số, [Field("trường"), Live(), trạng_thái, mảng_numpy])`: chạy thẳng trên vector đang nằm sẵn trên card, có bộ nhớ nóng `store.hot_state(...)` giữ lại giữa các lần gọi (suy giảm theo thời gian, va chạm...). Cùng mã chạy trên CPU để đối chiếu từng bit. Xem [hợp đồng](THUAT_TOAN_RIENG.md), [số đo](../results/algorithm.md). Cần `SYNBIT_PATH`; kho nén (`CompressedCompute`) và MLX chưa hỗ trợ.

</details>

## Chạy máy chủ

Chạy trong thư mục mã nguồn sau khi đã [cài thư viện](../README.md#bắt-đầu-trong-1-phút). Cấu hình mẫu mở kho `data/store` ở cổng `8765` trên máy này. Nếu đã có kho ở đường dẫn đó, hãy sao chép cấu hình và đặt `data` sang một thư mục khác để thử riêng.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m server.app server/config.example.json
```

Mở một cửa sổ PowerShell khác và chạy

```powershell
Invoke-RestMethod http://127.0.0.1:8765/health
```

**macOS và Linux**

```sh
.venv/bin/python -m server.app server/config.example.json
```

Mở một cửa sổ dòng lệnh khác và chạy

```sh
curl --fail http://127.0.0.1:8765/health
```

Yêu cầu trả thông tin kho, gồm số bản ghi. Nếu đã đặt mã truy cập, hãy gửi kèm `Authorization: Bearer <mã>`, kể cả khi gọi `/health`.

Để chạy với dữ liệu thật, sao chép [cấu hình mẫu](../server/config.example.json), đặt `dim` và `relations` theo dữ liệu, rồi dùng tệp mới thay cho cấu hình mẫu trong lệnh khởi động. Các đường dẫn `data` và `backup_dir` được tính từ thư mục chứa tệp cấu hình. [Cách phân quyền](#phân-quyền).

### Tham chiếu HTTP

Dấu hỏi trong bảng chỉ trường có thể bỏ qua. Gửi JSON khi yêu cầu có phần thân.

| Gọi | Thân (JSON) | Việc |
|---|---|---|
| `GET /health` | | số bản ghi; máy dự phòng thêm tình trạng sao chép; bật tự chuyển máy thì thêm quyền ghi |
| `GET /records/<khóa>` | | lấy lại vector và thuộc tính |
| `GET /records/<khóa>/links` | | liên kết đi ra và đi vào |
| `PUT /records/<khóa>/text` | `{"text"}` (`null` là gỡ) | gắn văn bản (quyền ghi) |
| `GET`, `PUT /records/<khóa>/parts` | `{"parts": [[...], ...]}` (`null` là gỡ) | nhiều vector của bản ghi (ghi cần quyền ghi) |
| `POST /texts`, `POST /parts` | `{"records": [{"key", "text" hoặc "parts"}]}` | ghi theo lô (quyền ghi) |
| `POST /search/hybrid` | `{"limit", "vectors"?, "text"?, "parts"?, "diversity"?, "weights"?, "where"?, ...}` | tìm lai |
| `POST /search/parts` | `{"vectors", "limit", "where"?}` | tìm theo nhiều vector |
| `POST /search/graph` | `{"field", "vector", "limit", "seeds"?, "min_score"?, "where"?, "paths"?, "diversity"?, "vector_weight"?, "graph_weight"?, "probes"?, ...như /expand}` | tìm vector, đi tiếp trên đồ thị, xếp hạng lại, trong một lời gọi |
| `POST /graph/communities` | `{"limit"?, "sample"?, "resolution"?, "where"?, ...}` | chia nhóm |
| `POST /records/list` | `{"after"?, "limit"?, "where"?, "allowed_keys"?}` | một trang khóa (≤ 10.000); trả `{"keys", "next"}` |
| `POST /links` | `{"links": [{"source", "target", "type", "weight"?}]}` | khai báo liên kết |
| `POST /links/feedback` | `{"updates": [{"source", "target", "type", "signal"}], "evidence", "rate"?}` | củng cố/làm yếu liên kết đã khai báo (quyền ghi, theo phạm vi mã); `signal` trong [-1, 1], phải có `evidence` |
| `POST /links/decay` | `{"fraction"}` | kéo mọi hệ số học được về 1 (chỉ quản trị viên) |
| `POST /links/rollback` | `{"version"}` | về một phiên bản học trước đó (chỉ quản trị viên) |
| `POST /links/learned` | `{}` | phiên bản, số liên kết có hệ số, lịch sử (chỉ quản trị viên) |
| `DELETE /links` | `{"source", "target", "type"}` | bỏ liên kết |
| `POST /index` | `{"field"}` | dựng (lại) chỉ mục tìm gần đúng |
| `POST /promote` | `{"force"?}` | nâng máy dự phòng thành máy chính (`force`: xem "Tự chuyển máy") |
| `PUT /records/<khóa>` | `{"vectors": {"trường": [...]}, "attributes"?: {...}}` | thêm hoặc thay |
| `POST /records/batch` | `{"records": [{"key": "...", "vectors": {"trường": [...]}, "attributes"?: {...}}]}` | thêm/sửa theo lô; trả `{"stored": số bản ghi}` |
| `GET /records/<khóa>/attributes` | | đọc thuộc tính |
| `PUT /records/<khóa>/attributes` | `{"attributes": {...}}` | thay thuộc tính, không đụng vector |
| `DELETE /records/<khóa>` | | xóa |
| `POST /search` | `{"field", "vector", "limit", "min_score"?, "allowed_keys"?, "where"?, "probes"?, "selective"?}` | tìm theo vector (`probes`: gần đúng; `selective`: lọc hẹp chỉ chấm dòng được giữ) |
| `POST /search/batch` | `{"field", "vectors": [[...], ...], "limit", "min_score"?, "allowed_keys"?, "where"?, "fast"?, "probes"?, "selective"?}` | nhiều câu một lần |
| `POST /expand` | `{"seeds": {khóa: điểm}, "allowed_keys"?, "where"?, "paths"?, "links"?, "direction"?, "relations"?, "max_hops"?, "min_strength"?}` | duyệt nhiều bước |
| `POST /expand/batch` | `{"seed_sets": [{khóa: điểm}, ...], ...như /expand}` | duyệt nhiều tập hạt giống |
| `POST /graph/pagerank` | `{"limit"?, "damping"?, "iterations"?, "tolerance"?, "personalize"?, "relations"?, "links"?, "direction"?, "min_strength"?, "allowed_keys"?, "where"?}` | PageRank (quyền đọc; khóa ngoài phạm vi của mã bị ẩn) |
| `POST /graph/path` | `{"source", "target", "max_depth"?, ...như trên}` | đường ngắn nhất theo số bước; 404 nếu không có |
| `POST /graph/components` | `{"limit"?, "sample"?, ...như trên}` | số, kích thước và các nhóm liên thông lớn nhất |
| `POST /graph/info` | `{...như trên}` | số nút, số cạnh, bậc |
| `POST /checkpoint` | | ghi bản chụp ngay |
| `POST /backup` | `{"name": "tên thư mục"}` | sao lưu khi đang chạy vào `backup_dir` |

Khóa có dấu `/` phải mã hóa (`%2F`) trong đường dẫn, nếu không `/<khóa>/attributes` bị hiểu là đọc thuộc tính. Sao lưu qua HTTP chỉ bật khi cấu hình có `"backup_dir"` (đường dẫn tính từ thư mục chứa tệp cấu hình); `name` là tên một thư mục con mới, không được chứa `/ \ :`, không ghi đè bản đã có.

Mọi yêu cầu kèm `Authorization: Bearer <mã>`. Không đặt mã nào thì máy chủ chỉ chịu nghe trên máy này (và ai gọi cũng là quản trị). **Không có HTTPS**: mở ra mạng thì đặt sau một cổng HTTPS.

### Phân quyền

`FUZZYGRAPH_TOKEN` là mã quản trị, không giới hạn. Thêm người dùng khác trong cấu hình; mỗi người một biến môi trường chứa mã. Ví dụ phần cần thêm vào tệp cấu hình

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

### Đọc đồ thị khi nhiều người hỏi

Dùng `readers` khi tải chính là đi theo liên kết hoặc tìm đường ngắn nhất. Đặt `"readers": 6` để dùng sáu tiến trình đọc phụ trên cùng máy như trong phép đo ở một triệu nút. Người dùng gọi cùng một địa chỉ và cổng. Hãy đo với số tiến trình phù hợp với RAM và chỗ trống trên đĩa của máy bạn.

![Khi đi theo liên kết hoặc tìm đường, tiến trình đọc trả lời ngay nếu bản sao đã cập nhật. Nếu bản sao còn chậm, yêu cầu được chuyển về kho chính.](images/read-routing.png)

Các tiến trình đọc chỉ trả lời tại chỗ cho `/expand` và `/graph/path` khi bản sao đã áp dụng các lần ghi mới. Nhờ chuyển về kho chính khi bản sao còn chậm, câu hỏi gửi sau một lần ghi đã báo thành công vẫn thấy dữ liệu mới. [Sơ đồ chia kết nối và chuyển yêu cầu](images/read-routing.svg).

Giữ `replica_buffer_bytes` lớn hơn 0. Xem `readers.ready` trong `GET /health` để biết bao nhiêu tiến trình đã sẵn sàng. Mỗi tiến trình cần chỗ trên đĩa cho một bản sao của kho và thêm RAM cho chỉ mục đồ thị. Khởi động hoặc tạo lại bản sao cần thời gian chép và kiểm tra dữ liệu, và thao tác ghi phải chờ trong lúc lấy bản sao từ kho chính. Mặc định `readers` là 0. Xem mức RAM, thời gian khởi động và số đo trên một triệu nút ở [so sánh với Neo4j](../results/compare_1m.md#10-đọc-đồ-thị-khi-nhiều-người-hỏi).

### Máy dự phòng

Trên máy thứ hai, dùng cùng `dim`, `k` và cấu hình quan hệ, thư mục `data` để trống, thêm:

```json
"primary": {"url": "http://may-chinh:8765", "token_env": "MA_MAY_CHINH", "poll_seconds": 1}
```

`MA_MAY_CHINH` chứa một mã quản trị của máy chính. Lần đầu máy này chép cả kho về (ghi ở máy chính chờ trong lúc nó chụp bản sao), sau đó cứ mỗi `poll_seconds` giây kéo các thao tác mới. Nó chỉ cho đọc; `GET /health` cho biết `replication.state`:

- `following`: đang theo kịp. `unreachable`: không gọi được máy chính, vẫn đọc được và tự thử lại.
- `behind`: tụt quá xa so với phần máy chính còn giữ (`replica_buffer_bytes`, mặc định 64 MB trong RAM, phải lớn hơn lô ghi lớn nhất; 0 là chỉ chép được bản đầu); `diverged`: hai bên lệch lịch sử; `failed`: lỗi khi áp thay đổi (xem log; nếu kho dự phòng đã hỏng thì `/health` trả 503 và `POST /promote` bị từ chối, phải khởi động lại). Cả ba đều **dừng kéo và không tự xóa gì**: muốn chép lại thì làm trống thư mục `data` rồi khởi động lại.

Máy chính hỏng: gọi `POST /promote` trên máy dự phòng để nó nhận ghi, rồi bỏ `primary` khỏi cấu hình (để nguyên thì lần khởi động sau máy từ chối chạy, tránh ghi đè dữ liệu mới). Giới hạn: sao chép **không đồng bộ** — máy chính chết đột ngột thì có thể mất vài giây cuối; không bật "Tự chuyển máy" thì chuyển bằng tay, và máy chính cũ sống lại mà vẫn nhận ghi sẽ làm hai bên tách đôi, phải tắt nó trước. Phần đã chép sang giống máy chính từng bit, kể cả thứ tự khi hai kết quả bằng điểm (đã kiểm trên cùng một máy, tính bằng CPU; hai máy khác phần cứng hoặc khác cách tính thì chưa kiểm).

**Sao chép bán đồng bộ (tùy chọn):** thêm `"replication": {"wait_for": 1, "timeout_seconds": 5}` vào cấu hình máy chính. Mỗi lần ghi, máy chính chờ đủ `wait_for` máy dự phòng xác nhận đã kéo tới thao tác đó rồi mới trả 200. Hết giờ thì trả **503** "đã lưu ở máy này nhưng N máy dự phòng chưa xác nhận": dữ liệu *có* trên máy chính, người gọi tự quyết định thử lại (ghi lặp cùng khóa là an toàn). Máy dự phòng nhận diện bằng mã `id` gửi kèm lần kéo (chỉ kéo hợp lệ mới tính); `primary.wait_seconds` (tối đa 10) cho máy dự phòng kéo dài hạn nên nhận thay đổi gần như tức thì. Giới hạn: xác nhận nghĩa là máy dự phòng *đã nhận* thao tác, chưa chắc đã ghi xuống đĩa của nó; chưa thử trên ba máy thật; chưa thử rút điện thật. Số đo và cách tái hiện: [results/sync_replication.md](../results/sync_replication.md).

### Tự chuyển máy

Hai máy không tự quyết được: mất đường nối giữa chúng thì máy nào cũng tưởng máy kia đã chết. Vì vậy cần thêm **trọng tài** chạy trên máy thứ ba. Trọng tài cấp một "giấy thuê" quyền ghi có hạn; chỉ máy đang giữ giấy mới nhận ghi. Không khai `failover` thì mọi thứ chạy như cũ.

```
python -m server.arbiter trong_tai.json          (MA_TRONG_TAI chứa mã bí mật)
```

```json
{"state": "trong_tai_trang_thai.json", "token_env": "MA_TRONG_TAI", "host": "0.0.0.0", "port": 8766}
```

| Mục của trọng tài | Mặc định | Ý nghĩa |
|---|---|---|
| `ttl_seconds` | 10 | giấy thuê có hạn bao lâu |
| `grace_seconds` | 2 | chờ thêm sau khi hết hạn rồi mới cấp cho máy khác |
| `max_lag_operations` | 1000 | máy dự phòng thiếu nhiều hơn số thao tác này thì không được tự lên |

**Cả máy chính lẫn máy dự phòng** thêm vào cấu hình (máy nào không khai thì vẫn ghi tự do, hai bên có thể tách đôi):

```json
"failover": {"arbiter": "http://trong-tai:8766", "token_env": "MA_TRONG_TAI",
             "renew_seconds": 1, "timeout_seconds": 2}
```

Diễn biến:

- Máy chính xin lại giấy đều đặn. Không xin được thì nó **tự ngừng ghi** (mã 503) trước khi trọng tài cấp giấy cho máy khác; vẫn đọc được.
- Máy chính chết hoặc đứt đường tới trọng tài: sau khoảng `ttl_seconds + grace_seconds` (12 giây) máy dự phòng được cấp giấy và thành máy chính. Nó nhớ việc này qua các lần khởi động, kể cả khi cấu hình còn `primary`.
- Mỗi lần giấy sang máy khác, số "đời" tăng một. Máy chính cũ sống lại mang đời cũ nên không được cấp nữa. Muốn nó làm máy dự phòng mới: làm trống thư mục `data`, thêm `primary` trỏ sang máy đang chính.
- Máy chính khởi động lại phải chờ giấy của lần chạy trước hết hạn (tối đa ~12 giây) mới ghi tiếp.
- Trọng tài chết: hết hạn giấy thì **không máy nào ghi được** và không ai tự lên; trọng tài chạy lại là tiếp tục.
- `POST /promote` vẫn phải được trọng tài đồng ý. `{"force": true}` chỉ bỏ qua giới hạn thiếu dữ liệu (kể cả máy đang `behind`/`diverged`, nghĩa là chấp nhận mất phần thiếu), không bao giờ cướp giấy còn hạn.
- `GET /health` thêm `failover`: `writable` (máy này đang ghi được không), `epoch` (đời), `reason` (vì sao không). Bên gọi tự tìm máy đang ghi được qua mục này; synGraph không chuyển địa chỉ hộ.

Điều kiện và giới hạn:

- Đồng hồ máy kho và trọng tài phải chạy gần cùng tốc độ (lệch dưới `grace_seconds` trong một hạn giấy); không cần chỉnh đúng cùng giờ.
- **Đừng xóa tệp trạng thái của trọng tài**: đó là nơi duy nhất nhớ máy cũ đã hết quyền.
- Sao chép vẫn không đồng bộ: vài giây cuối trước khi máy chính chết có thể mất. Giới hạn `max_lag_operations` tính theo lần xin giấy cuối, nên không thấy được các thao tác ghi sau đó.
- Máy chính bị mất quyền vẫn trả lời đọc, dữ liệu có thể đã cũ.
- Lần ghi đang dở lúc giấy hết hạn trả 503 "may or may not survive": bên gọi phải coi là chưa chắc đã lưu.
- Đã thử bằng tiến trình thật trên **một máy** (Windows, và Linux trong Docker): giết, đóng băng, cắt đường mạng giả lập. Chưa thử trên ba máy thật.

## Đảm bảo và giới hạn

**Sao lưu.** Dùng `store.backup("thư_mục_mới")` hoặc bật `backup_dir` và gọi `POST /backup`. Việc ghi chờ trong lúc chép. Hãy mở bản sao trong một thư mục riêng và kiểm tra số bản ghi cùng vài truy vấn đã biết trước khi cần dùng nó để khôi phục. Kho từ một lần sao lưu bị ngắt giữa chừng sẽ bị từ chối khi mở.

- Thao tác đã trả lời thành công thì còn lại sau khi tiến trình bị giết (đã thử bằng cách giết tiến trình thật). Mất điện: đã **mô phỏng** hậu quả (nhật ký bị cắt ở bất kỳ byte nào của bản ghi cuối, đuôi nhật ký toàn số 0, trang tệp vector chưa xuống đĩa bị mất hoặc thành rác, bản chụp dở, mất điện lặp lại nhiều lần khi đang phục hồi) và kho mở lại đúng; **chưa thử rút điện thật** trên ổ thật.
- Mỗi dòng vector có mã kiểm (CRC32) lưu trong bản chụp; mở lại thấy dòng đang dùng bị đổi dù một bit thì báo lỗi rõ trường và dòng. Kho tạo trước khi có mã kiểm vẫn mở được; mã kiểm có từ bản chụp kế tiếp.
- Một thư mục chỉ một tiến trình mở. Sao lưu khi đang chạy bằng `backup()` hoặc `POST /backup`; muốn có máy chạy song song thì xem "Máy dự phòng".
- Kho đã có liên kết khai báo: mã cũ không đọc được nhật ký chứa liên kết, và mở bản chụp rồi chụp lại bằng mã cũ sẽ **làm mất liên kết**.
- Trên Windows, trình quét nền đôi khi giữ tệp trong chốc lát làm việc thay tệp bản chụp thất bại; kho thử lại tối đa ~1 giây rồi mới báo lỗi thật.
- Gặp tệp hỏng thì dừng và báo lỗi, không tự bỏ dữ liệu.
- Kho có thuộc tính dùng thêm hai loại bản ghi nhật ký; mã cũ (trước 2026-12-14) không đọc được kho đã ghi thuộc tính. Kho cũ mở bằng mã mới bình thường.
- Bảng cạnh và khóa vẫn nằm trong RAM (~0,5 KB mỗi bản ghi với 4 quan hệ: 10 triệu bản ghi ≈ 5 GB); chỉ vector nằm trên đĩa. Mở kho đọc toàn bộ vector một lượt để kiểm CRC nên kho cũng phải đọc hết từ đĩa mỗi lần mở.
- Dựng bảng gần đúng (`Ivf`) có thể **sót cạnh**: 100.000 bản ghi, probes=8, sót 7-14% (dữ liệu nhân tạo); nhanh 3,4 lần so với chính xác. Không sinh cạnh sai, chỉ thiếu.
- Mac: đường MLX qua bài kiểm tra chỉ chạy bằng CPU trên Windows; **tốc độ trên GPU Mac chưa đo**. Đường Vulkan của Synbit không dùng được trên Mac (MoltenVK không đảm bảo làm tròn float32 như chuẩn đòi hỏi).
- `upsert_many` ghi cả lô thành một bản ghi nhật ký: chết trước khi trả lời thì lô còn đủ hoặc mất cả. `link_many` thì **không**: có thể còn lại một phần đầu lô. Mã cũ không đọc được nhật ký kiểu mới (lô, kèm số dòng); mã mới đọc được nhật ký cũ. Người đọc khác không thấy giữa lô. Máy chủ tự gom các lần ghi lẻ (`PUT /records/{khóa}`) đến cùng lúc, tối đa 64 lần một nhóm: mỗi bản ghi vẫn là một thao tác riêng (cùng bit, cùng nhật ký, sai một bản ghi không hỏng cả nhóm), chỉ ép đĩa một lần. Trong lúc chờ đĩa, người đọc vẫn được phục vụ và chỉ thấy bản ghi mới sau khi nó đã xuống đĩa. Một nhóm không phải "cả lô hoặc không gì": chết giữa chừng có thể còn lại một phần, nhưng lần ghi nào đã trả lời thành công thì không mất. Xóa, đổi thuộc tính, liên kết và lô vẫn đi từng việc một. HTTP vẫn chịu giới hạn kích thước thân yêu cầu.

**Phạm vi đã thử.** Một kho vẫn phải vừa một máy, kể cả khi có bản sao hoặc tiến trình đọc. Hệ thống tự chuyển máy mới được thử với các tiến trình trên cùng một máy. [Giới hạn khi tự chuyển máy](#tự-chuyển-máy) · [Lộ trình](LO_TRINH.md).
