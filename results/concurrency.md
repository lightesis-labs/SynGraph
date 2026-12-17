# Nhiều người gọi máy chủ cùng lúc (2026-12-14)

Chạy lại: `python bench/concurrency_bench.py` (ghi `results/concurrency.json`). Máy chủ chạy tiến trình riêng; mỗi người gọi một luồng, một kết nối giữ nguyên, gọi liên tục 5 giây. 20.000 bản ghi × 2 vector 384 chiều nhân tạo, K=16, seed 0, `compute: cpu`, không chỉ mục gần đúng. Bảng đầu và phần Linux dưới đây đo bản **trước khi gom**, chỉ `cpu`; đường GPU và bản có gom nằm ở phần "Gom yêu cầu" cuối trang.

Loại việc: `expand` duyệt từ 3 hạt giống; `search` tìm 10 kết quả; `write` sửa từng bản ghi; `batch` sửa 100 bản ghi một lần; `mixed` 90% duyệt, 10% sửa lẻ.

## Windows

Windows 11 10.0.26300, i5-13600K (20 luồng), Python 3.14.5, NumPy 2.5.5, `OPENBLAS_NUM_THREADS=6`. Máy dùng chung với phiên khác (CPU 21–27% lúc đo): xem số như cỡ độ lớn.

| Việc | Người gọi | Yêu cầu/giây | Bản ghi ghi/giây | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|
| expand | 1 | 2971 | | 0,30 | 0,89 |
| expand | 4 | 3564 | | 1,07 | 2,26 |
| expand | 16 | 3250 | | 4,72 | 8,80 |
| expand | 64 | 3246 | | 19,0 | 29,5 |
| search | 1 | 829 | | 1,06 | 2,54 |
| search | 4 | 1138 | | 3,28 | 6,92 |
| search | 16 | 1226 | | 12,4 | 27,6 |
| search | 64 | 642 | | 90,5 | 239 |
| write | 1 | 144 | 144 | 6,64 | 11,1 |
| write | 4 | 189 | 189 | 19,9 | 33,5 |
| write | 16 | 191 | 191 | 82,8 | 114 |
| write | 64 | 210 | 210 | 313 | 417 |
| batch | 1 | 18 | 1795 | 51,8 | 145 |
| batch | 4 | 20 | 2014 | 185 | 305 |
| batch | 16 | 23 | 2334 | 736 | 1000 |
| batch | 64 | 29 | 2932 | 2760 | 3925 |
| mixed | 1 | 1339 | 104 | 0,27 | 7,19 |
| mixed | 4 | 1173 | 123 | 1,12 | 15,2 |
| mixed | 16 | 1074 | 119 | 13,6 | 39,1 |
| mixed | 64 | 1070 | 107 | 55,5 | 143 |

Không yêu cầu nào lỗi.

- **Đọc đã đầy từ 4 người gọi.** Kho xử lý từng thao tác trên một luồng, nên thêm người gọi chỉ làm xếp hàng dài hơn (độ trễ tăng gần theo số người), không tăng số yêu cầu/giây.
- **Muốn ghi nhiều thì gửi lô**: 100 bản ghi một lần nhanh gấp khoảng 10–14 lần ghi lẻ.
- `search` với 64 người gọi từng tụt còn khoảng một nửa. Đo lại ngày 2026-12-15 (4/16/32/64 người gọi, cùng một lượt): 699 / 690 / 679 / 842 yêu cầu/giây, **không tụt**; lần đo cũ khớp với lúc máy bận. Xem [concurrency_many.md](concurrency_many.md).

## Lỗi đã tìm ra: kẹt 44 ms trên Linux

Máy chủ ghi phần đầu và phần thân trả lời bằng hai lần gửi. Trên Linux, cách gom gói nhỏ của mạng (Nagle) giữ lần gửi thứ hai cho tới khi bên nhận xác nhận, mà bên nhận hoãn xác nhận khoảng 40 ms. Chỉ xảy ra trên kết nối giữ nguyên; Windows không thấy. Sửa: `disable_nagle_algorithm = True` trong `server/app.py`. Bài kiểm `test_a_kept_connection_does_not_stall_between_requests` hỏng khi bỏ dòng sửa (44 ms > 30 ms).

Đo trong Docker trên cùng máy (WSL2 6.6.87.2, Python 3.12.16, 16 luồng, `OPENBLAS_NUM_THREADS=6`), cùng bộ đo, tùy chọn `--clients 1 16 --workloads expand search mixed`:

| Việc | Người gọi | Trước: yêu cầu/giây, p50 | Sau: yêu cầu/giây, p50 |
|---|---:|---|---|
| expand | 1 | 23, 44,0 ms | 2585, 0,35 ms |
| expand | 16 | 362, 44,0 ms | 2024, 7,47 ms |
| search | 1 | 22, 44,0 ms | 651, 1,43 ms |
| search | 16 | 355, 44,0 ms | 964, 15,7 ms |
| mixed | 1 | 22, 44,0 ms | 1059, 0,50 ms |
| mixed | 16 | 353, 44,0 ms | 1077, 13,5 ms |

## Gom yêu cầu đồng thời: trước và sau (2026-12-14)

**Thay đổi.** Máy chủ nay (1) gom các câu tìm `search` đang xếp hàng cùng lúc thành một lượt tính trên card (`compute.batch_bit_exact`; kết quả giống từng bit với tính từng câu, chỉ khi `compute: cuda`, CPU vẫn tính từng câu); (2) gom tối đa 64 lần ghi lẻ `PUT /records/{khóa}` đến cùng lúc thành một lần ép đĩa, mỗi bản ghi vẫn là thao tác riêng trong nhật ký; (3) trong lúc chờ đĩa, người đọc vẫn được phục vụ và chỉ thấy bản ghi sau khi nó đã xuống đĩa. Mã: `server/app.py`, `syngraph/durable.py`, `syngraph/store.py`; kiểm thử `tests/test_grouping.py`.

**Cách đo.** Cùng bộ đo `bench/concurrency_bench.py` như trên (20.000 bản ghi × 2 vector 384 chiều, K=16, seed 0, 5 giây mỗi mức, 1/4/16/64 người gọi), chạy xen kẽ "trước" (bản chép của mã cũ) và "sau" (mã hiện tại), mỗi cặp 3 vòng, lấy **số giữa** của 3 vòng. Do các phiên khác dùng chung máy, script chờ tải CPU < 20% hai lần liên tiếp rồi mới chạy (tối đa 30 phút), nên có vài ô chạy lúc tải 20-33%. Dữ liệu thô: `results/concurrency_ab/*.json` (tên `compute_trước/sau_việc_vòng`); dựng bảng: `python bench/concurrency_ab_table.py results/concurrency_ab`. Windows 11, i5-13600K, card NVIDIA, Python 3.14.5, NumPy 2.5.5, `OPENBLAS_NUM_THREADS=6`. Không yêu cầu nào lỗi (cột "lỗi" bằng 0 ở cả 24 ô).

Yêu cầu/giây (giữa của 3 vòng), trước → sau:

| compute | Việc | 1 | 4 | 16 | 64 |
|---|---|---:|---:|---:|---:|
| cuda | search | 1315 → 1314 | 1378 → 1858 | 1240 → 2724 | 1344 → 3087 |
| cuda | write | 313 → 304 | 324 → 481 | 283 → 576 | 267 → 627 |
| cuda | mixed | 1747 → 1700 | 1433 → 2071 | 1118 → 1529 | 1241 → 1738 |
| cpu | search | 904 → 908 | 1274 → 1310 | 1262 → 1231 | 1225 → 1263 |
| cpu | write | 193 → 194 | 210 → 244 | 205 → 298 | 210 → 312 |
| cpu | mixed | 1405 → 1404 | 1218 → 1606 | 1342 → 1612 | 1449 → 1863 |

Độ trễ p50 → p99 (ms), 64 người gọi:

| compute | Việc | Trước | Sau |
|---|---|---|---|
| cuda | search | 46,9 → 65,4 | 20,6 → 39,0 |
| cuda | write | 244 → 380 | 96,7 → 153,8 |
| cpu | write | 313 → 477 | 208 → 298 |
| cpu | search | 48,2 → 92,2 | 48,4 → 89,3 |

**Đọc kết quả.**
- **Tìm trên card là nơi được lợi nhất**: 64 người gọi từ 1344 lên 3087 yêu cầu/giây (2,3 lần), độ trễ p50 giảm hơn một nửa. Một người gọi thì không đổi (không có gì để gom, và không chậm đi).
- **Ghi lẻ nhanh hơn 1,2-2,3 lần khi có từ 4 người gọi trở lên** (cuda 64 người: 267 → 627; cpu: 210 → 312), vì cả nhóm chỉ ép đĩa một lần. Ghi lẻ của một người gọi vẫn ~3-5 ms (đĩa).
- **CPU search không đổi** (nằm trong dao động giữa các vòng: 1231 so với 1262): đúng như thiết kế, CPU không gom.
- **Trong lẫn đọc-ghi, người đọc được lợi, người ghi trả giá**: đọc p50 ở 16 người giảm 12,8 → 7,8 ms (cuda), 10,8 → 7,2 ms (cpu), nhưng ghi p50 tăng 18,6 → 26,9 ms (cuda), 15,5 → 24,8 ms (cpu) và p99 ghi tăng (46,9 → 94,6 ms cuda 16 người). Lý do: một lần ghi phải chờ nhóm đầy hoặc nhóm trước xong. Đây là đánh đổi có chủ ý (đọc không còn đứng chờ đĩa); ai cần độ trễ ghi thấp nhất khi gần như chỉ có ghi thì chưa có nút chỉnh `GROUP_LIMIT`.
- **Hạn chế.** Mỗi ô mới 3 vòng 5 giây, một máy, dữ liệu nhân tạo, 20.000 bản ghi, tải máy không hoàn toàn êm nên chênh dưới ~10% (ví dụ cuda mixed 1 người 1747 → 1700) nằm trong nhiễu. Chưa đo qua mạng thật, chưa đo kho lớn hơn 20.000.

## Câu chậm và lệnh ghi bị bỏ đói (2026-12-15)

Đã đo thêm tìm lai (`hybrid`, `hybrid_mixed`, văn bản rút theo luật Zipf) và tách thời gian của 1% câu chậm nhất nhờ dòng đầu `Server-Timing`. Phát hiện chính: khi nhiều người tìm lai, lệnh ghi phải chờ tới 0,75–0,98 giây, vì mỗi câu tìm chiếm một chỗ trong hàng của luồng kho. Đã sửa để mỗi đợt tìm chỉ chiếm một chỗ: ghi nhanh hơn 4,4–5,7 lần. Xem [tail_latency.md](tail_latency.md).
