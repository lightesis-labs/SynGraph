# Đường ghi chạy trên card (2026-12-14)

**Việc làm:** mỗi lần ghi, kho phải (a) tính điểm bản ghi mới với cả kho, (b) tìm những danh sách láng giềng bản ghi mới phải chen vào ("ai nhận"), (c) tìm những danh sách đang chứa bản ghi bị xóa/sửa ("ai giữ"). Trước đây (a) chạy trên card nhưng (b), (c) kéo cả hàng điểm hoặc cả bảng cạnh về CPU. Nay (b), (c) cũng chạy trên card, đọc bản sao bảng cạnh nằm sẵn trên card; chỉ vài dòng thật sự đổi mới được gửi đi, và chỉ vài mục kết quả được kéo về.

**Cách đo:** `python bench/card_write_bench.py N --dim 128` (ghi `card_write_100k.json`, `card_write_300k.json`, `card_write_1m.json`). Dữ liệu `bench/card_walk_bench.py:data` (cụm ~20 bản ghi), K=16, ngưỡng 0,8, một quan hệ, **bảng dựng chính xác trên card** (không gần đúng). Trung vị 60 lần (sửa/thêm) hoặc 30 lần (xóa); `upsert_many` 256 bản ghi một lần. RTX 4070 (driver 610.88), i5-13600K, Windows 11, Python 3.14, NumPy 2.5. Máy dùng chung, số có thể lệch vài chục phần trăm. `card` = mọi phần lọc trên card; `host` = chỉ tính điểm trên card, lọc trên CPU (cách cũ).

| Bản ghi | Việc | Lọc trên CPU | Lọc trên card |
|---|---|---|---|
| 100k | sửa một bản ghi | 3,77 ms | 4,56 ms |
| 100k | thêm một bản ghi | 1,10 ms | 2,26 ms |
| 100k | xóa một bản ghi | 2,79 ms | 2,58 ms |
| 100k | `upsert_many` 256 | 0,132 s | 0,161 s |
| 300k | sửa | 7,11 ms | 6,12 ms |
| 300k | thêm | 1,82 ms | 3,86 ms |
| 300k | xóa | 6,19 ms | **2,89 ms** |
| 300k | `upsert_many` 256 | 0,330 s | **0,201 s** |
| 1M | sửa | 20,0 ms | **10,0 ms** |
| 1M | thêm | **4,44 ms** | 7,85 ms |
| 1M | xóa | 19,5 ms | **6,29 ms** |
| 1M | `upsert_many` 256 | 0,906 s | **0,335 s** |

**Kết luận đo được:**
- Card thắng rõ ở việc "ai giữ" (xóa, sửa) và ở lô lớn từ khoảng 200 nghìn bản ghi: 1M bản ghi xóa 3,1 lần nhanh hơn, sửa 2 lần, lô 256 bản ghi 2,7 lần. Công việc này quét cả bảng cạnh, mà bảng đã nằm sẵn trên card.
- **Kết quả âm:** thêm **một** bản ghi trên card chậm hơn CPU ở mọi cỡ đã đo (kể cả 1M: 7,85 so với 4,44 ms). Lý do: mỗi lần gọi card tốn một cái giá cố định (khởi chạy ~30 µs, kéo về ~8 µs), một lần thêm cần ~8 lần gọi (đếm, cộng dồn, ghi, bốn lần kéo về), trong khi CPU chỉ lọc vài mục đạt ngưỡng. Vì vậy mặc định: phần "ai giữ" chạy trên card khi kho ≥ 200.000 dòng; phần "ai nhận" chỉ khi một lô ≥ 8 câu (`GpuCompute(write_rows=200_000, write_batch=8)`).
- Kho nhỏ (≤ 100k): card không lợi, mặc định giữ trên CPU.
- **Gộp các lần gọi card của một lần thêm lẻ (2026-12-14):** thay vì kéo cả hàng điểm (4 MB ở 1M) hay gọi ~15 lần nhỏ, chạy tính điểm rồi **một** kernel gom (`collect`) chỉ giữ các mục ≥ ngưỡng vào một bộ đệm gọn, kéo về **một lần**. CPU lọc trên vài mục đó (`SparseScores`). Luồng nào thấy quá 4 mục thì cả câu hỏi quay về cách kéo cả hàng (kết quả vẫn giống từng bit, kiểm trong `test_collecting_only_hits_matches_dense_host_scores`). Đo bằng `python bench/card_write_bench.py N --dim 128` (3 chế độ: `card` = lọc hết trên card, `sparse` = gom gọn, `host` = kéo cả hàng):

| Kho | thêm lẻ: host (kéo cả hàng) | thêm lẻ: gom gọn | thêm lẻ: lọc hết trên card | `upsert_many` 256: host / gom gọn / card |
|---|---|---|---|---|
| 100k | 1,14 ms | 1,27 ms | 2,45 ms | 0,260 / 0,242 / 0,213 s |
| 300k | 1,92 ms | **1,57 ms** | 4,69 ms | 0,411 / 0,309 / 0,269 s |
| 1M | 4,87 ms | **2,44 ms** | 8,32 ms | 0,889 / 0,386 / 0,356 s |

  Gom gọn nhanh gấp đôi ở 1M, hòa ở 100k, nên mặc định `sparse_rows=200_000`. Thêm lẻ vẫn **không** nên lọc hết trên card (chậm hơn 2–3 lần: phí mỗi lần gọi). Máy đo có tiếng ồn từ các tiến trình khác nên số tuyệt đối lệch vài chục phần trăm giữa các lần chạy (ví dụ `host` 1M: 4,44 ms ở lần trước, 4,87 ms lần này); đọc theo tỉ lệ. Số liệu thô: `results/card_write_sparse_*.json`.
- **Lô nhỏ (2–7 bản ghi) mất oan 22 ms (2026-12-14):** đo `upsert_many` lô 2 ở 300k thấy 27 ms (gấp 9 lần hai lần thêm lẻ), ở mọi chế độ kể cả CPU. Nguyên nhân không nằm ở card: khi lô toàn bản ghi mới, bước "ai giữ dòng bị bỏ" nhận danh sách dòng rỗng nhưng vẫn quét cả bảng 300k × 16 trên CPU rồi trả về rỗng (cProfile: `compute.holders` 21 ms/lần). Sửa: danh sách rỗng thì trả rỗng ngay. Sau sửa, lô 2: 27 → 5,2 ms, lô 4: 30 → 7,7 ms, lô 7: 33 → 10,5 ms (≈ 1,5 ms mỗi bản ghi, bằng thêm lẻ); lô 256 không đổi đáng kể (0,26 s). Số thô: `results/card_write_small_300000.json`. Bài học: đo phí cố định của lô nhỏ bằng cProfile trước khi tối ưu số lần gọi card.
- Dựng bảng chính xác trên card tránh được cạnh bị sót của cách gần đúng (83% cạnh thật giữ lại ở 1M × 768 theo [scale_1m.md](scale_1m.md)). 1M × 128: 227 s. 100k × 768: 9,3 s (ngày 2026-12-14, `phase_probe`, trước khi đổi kernel tính điểm: 18,1 s; xem dưới).

## Kernel tính điểm xếp ô 8×8

Kernel tính điểm cũ chỉ tái dùng mỗi vector ứng viên cho 8 câu hỏi; nay mỗi luồng lo ô 8 ứng viên × `width` câu, đọc mỗi vector một lần cho cả ô. Kết quả giống từng bit kernel cũ (kiểm với số ứng viên 1, 7, 8, 9, 257, 1003 và lô 2, 8, 9, 19: `tests/test_card_write.py`). 100k × 768: lô 64 câu 8,8 → 3,5 ms (1,0 → 2,8 TFLOP/s), lô 512 câu 67,6 → 24,2 ms (3,3 TFLOP/s); dựng bảng chính xác 18,1 → 9,3 s.

## Bài học để lại

- Kernel với quá ít luồng bị chờ bộ nhớ: 196 luồng × 512 dòng × 16 lần đọc tốn 4,6 ms; chia sao cho ≥ 16.000 luồng (`rows_per_thread`) đưa còn 1,5 ms.
- Ngôn ngữ SynBit có `ATOMIC_ADD` nhưng **không trả giá trị cũ**, nên không gom mảng thưa bằng một lần chạy: dùng hai lần chạy (đếm theo luồng, CPU cộng dồn, ghi vào đúng chỗ).
- Hỏi "dòng nào đổi từ lần trước" bằng quét `stamps` 1M dòng tốn ~1,2 ms mỗi lần; nay dùng nhật ký sửa (≤ 4096 dòng, quá thì quét như cũ): `EdgeTable.changed_since`. So mặt nạ cũ/mới theo từ 8 byte: nhanh hơn ~8 lần.
- Mỗi phép đo có thể kiểm lại bằng `python -m unittest discover -s tests -p "test_card_w*.py"` (bit-giống CPU, gồm cả hòa điểm) và `test_edge_log.py`. Thử đột biến: sửa so sánh trong kernel "ai nhận"/"ai giữ" thì bài kiểm thất bại (4 đột biến đều bị bắt).
