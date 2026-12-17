# Ghi chép cho bài báo

## Bảng cạnh tính sẵn thay cho tìm vector lúc hỏi (2026-12-12)
- **Nguyên lý.** Cạnh mềm giữa hai bản ghi chỉ phụ thuộc vector đã lưu và ngưỡng, không phụ thuộc câu hỏi. Ứng dụng đầu tiên tìm lại nó bằng 4 phép tìm mỗi nút mỗi bước.
- **Giữ đúng kết quả.** Lọc phạm vi sau khi đọc bảng; danh sách bị cắt ở K mà lọc xong còn thiếu thì quét sống phép đó. (Nguồn: syngraph/traverse.py, tests/test_exact.py)
- **Phương pháp đo.** 20.000 bản ghi × 3 vector 1024 chiều nhân tạo, seed 7, 200 câu hỏi; ngưỡng 0,7, 2 bước, beam 3, 4 mỗi phép tìm, trả 5, nhân 0,8. "Tìm sống" là quét NumPy trên CPU, không phải Milvus. Windows 11, Python 3.14, CPU 20 luồng. (Nguồn: bench/chain_bench.py -> results/chain_edges.json)
- **Kết quả âm.** K=8 khi chỉ thấy 10% dữ liệu: 41% phép phải quét dự phòng, lợi còn ~2 lần. Bảng tính theo khối ma trận lệch ~5e-8 so với tính từng vector, đủ để đổi chỗ hai mục bằng điểm. (Nguồn: số đo lần đầu, H:\SynBit\results\chain_edges.md)
- **Chưa kiểm.** Thời gian thật trong ứng dụng đầu tiên với Milvus. Bản chuẩn ở đây loại chính bản ghi trước khi lấy 4 kết quả; chưa đối chiếu xem Milvus trong ứng dụng đầu tiên có để bản ghi tự chiếm một chỗ không.

## Cập nhật bảng cạnh tại chỗ (2026-12-12)
- **Phương pháp.** Thêm: tính danh sách của bản ghi mới, rồi chèn nó vào top K của những bản ghi mà nó lọt vào. Xóa/sửa: gỡ khỏi mọi danh sách; chỉ danh sách đã bị cắt ở K mới phải tính lại. Cờ 'bị cắt' được phép thừa, không được thiếu. (Nguồn: syngraph/store.py, tests/test_store.py)
- **Số liệu.** 20.000 bản ghi: thêm 38 ms, sửa 37 ms, xóa 2,6 ms, nạp một lượt 15 s; 80.000/80.000 danh sách trùng dựng lại. (Nguồn: bench/update_bench.py -> results/updates.json)
- **Kết quả âm.** Nạp bằng thêm từng cái: 394 s. Bằng điểm ở mép top K thì việc chọn bản ghi phụ thuộc làm tròn (nhân ma trận theo khối so với từng vector). (Nguồn: results/updates.md)

## Tính điểm trên card qua Synbit CUDA (2026-12-12)
- **Phương pháp.** Vector để sẵn trên card theo cột; mỗi luồng lo một vector ứng viên, đọc một lần cho `width` câu hỏi. Chọn top K và cập nhật bảng vẫn ở CPU, dùng chung cho cả hai đường. RTX 4070 driver 610.88, i5-13600K, Python 3.14.5, NumPy 2.5.5, seed 7, card đang dùng chung. (Nguồn: syngraph/compute.py, bench/gpu_bench.py)
- **Số liệu.** 100.000 bản ghi: dựng bảng 372 s -> 200 s, thêm 1 bản ghi 79 ms -> 9,2 ms, điểm cho 512 câu hỏi 752 ms -> 146 ms (width=16). 20.000: 21,7 -> 18,3 s; 21 -> 5,8 ms; 146 -> 70 ms (width=8). Bảng lệch tối đa 2,1e-6. (Nguồn: results/gpu.json, results/gpu.md)
- **Kết quả âm.** width=1: card chậm hơn CPU (1.562 ms so với 752 ms ở 100.000). Dựng bảng chỉ nhanh 1,2-1,9 lần. (Nguồn: results/gpu.md)
- **Đã kiểm.** 9/9 bài kiểm tra đạt trên máy có card, gồm thêm/sửa/xóa/lưu qua CUDA so với dựng lại bằng CPU. (Nguồn: tests/test_store.py, lệnh `python -m unittest discover -s tests` với `SYNBIT_PATH`)

## Dữ liệu lớn, kho bền, chạy trên Mac (2026-12-13)
- **Phương pháp.** Bản nén int8 có sai số thật của từng vector (‖v−v̂‖) nên loại chắc chắn các dòng không đạt ngưỡng, dòng còn lại tính lại bằng float32: kết quả giống bản chuẩn. Dựng bảng gần đúng bằng cụm k-means trên mặt cầu (IVF). Kho trên đĩa: nhật ký ghi trước (CRC, fsync), bản chụp nguyên tử, dòng vector không bị ghi đè khi bản chụp còn dùng. (Nguồn: syngraph/compressed.py, ivf.py, journal.py, durable.py)
- **Môi trường đo.** i5-13600K, Windows 11 10.0.26300, Python 3.14.5, NumPy 2.5.5 (OpenBLAS), seed 7, 1024 chiều, K=16, `OPENBLAS_NUM_THREADS=6`. Lệnh: `python bench/scale_bench.py`. Máy dùng chung với phiên khác. (Nguồn: results/scale.json, results/scale.md)
- **Số liệu.** 100.000 bản ghi: dựng bảng chính xác 207-212 s, gần đúng probes=8 62 s với 93% (nhóm rõ) / 86% (nhóm mờ) cạnh; probes=32: 86 s, 99% / 96%. Kho trên đĩa 100.000: nạp 61 s, thêm 1 bản ghi 80 ms, mở lại chạy 100 thao tác 7,2 s, 2,5 GB. (Nguồn: results/scale.md)
- **Kết quả âm.** (1) Bản nén chậm hơn 3,8 lần (CPU giải nén int8→float32 mất nhiều hơn phép nhân); chỉ có lợi RAM. (2) IVF ở 20.000 chỉ nhanh 1,5-1,8 lần; ở 100.000 nhóm mờ sót tới 14%. (3) Lần đo đầu sai 15-25 lần vì 20 luồng BLAS trên CPU lõi lai (102 s so với 7 s) và vì Windows hạ tốc độ tiến trình nền (quét 3 ms thành 6-12 ms): phải ghi số luồng và trạng thái này trong mọi số đo. (Nguồn: docs/THIET_KE.md, results/scale.md)
- **Mac.** MoltenVK (M3 Max, macOS 15.0, MoltenVK 1.2.9) báo `shaderRoundingModeRTEFloat32=false` nên đường Vulkan của Synbit, vốn cần làm tròn float32 đúng chuẩn để so bit với CPU, bị từ chối; dùng MLX thay. Nguồn: https://vulkan.gpuinfo.org/displayreport.php?id=32536. MLX chỉ được kiểm chạy bằng CPU trên Windows (tests/test_store.py): chưa có số đo GPU Mac.
- **Đã kiểm.** 71 bài kiểm tra đạt (kể cả CUDA, MLX-CPU): giết tiến trình thật ở nhiều điểm, đuôi nhật ký đứt, nhật ký hỏng giữa chừng, đĩa đầy giả lập, nhiều luồng. Chưa thử rút điện. Thử bỏ tính chất "không ghi đè dòng cũ" thì các bài giết tiến trình vẫn đạt: bài riêng `test_later_writes_never_touch_what_the_snapshot_uses` mới bắt được. (Nguồn: tests/test_durable.py)

## Làm ấm lúc khởi động (2026-12-13)
- **Phương pháp.** `warm()` chạy một câu hỏi toàn 0 trên từng trường để buộc dựng bản sao trên card / bản nén / trang tệp trước câu hỏi thật. Mỗi dòng đo trong tiến trình mới. (Nguồn: syngraph/store.py, bench/warm_bench.py -> results/warm.json)
- **Số liệu.** Card, 20.000 bản ghi: câu hỏi đầu 397 -> 0,8 ms, lần ghi đầu 800 -> 9 ms, làm ấm tốn 1,2 s. CPU thuần: không đổi. Bản nén: câu hỏi đầu 557 -> 35 ms. (Nguồn: results/warm.md)
- **Kết quả âm / phát hiện.** Làm ấm một mình chưa đủ: lần ghi đầu sau khi mở vẫn 1,7-2,3 s vì bảng nở gấp đôi và bản sao trên card dựng lại; phải chừa chỗ khi mở. Chưa có: bản sao trên card nở dần không dựng lại, bộ nhớ đệm kết quả câu hỏi, đo đĩa nguội. (Nguồn: results/warm.md)

## Chép qua lại giữa card và CPU (2026-12-13)
- **Nguồn:** results/transfer.md, results/transfer.json, bench/transfer_bench.py.
- **Cách đo:** dữ liệu ngẫu nhiên chuẩn hóa, chiều 1024, hạt giống 7, trung vị 7 lần, i5-13600K + RTX 4070 (driver 610.88), `OPENBLAS_NUM_THREADS=6`.
- **Kết quả:** câu hỏi lẻ gần như không mất thời gian vào chép (≤ 6%), card nhanh hơn CPU 5–12 lần. Lô 256 câu ở 100k bản ghi: tính 42 ms, kéo về 48 ms (102 MB), CPU lọc + top-K 203 ms.
- **Ý nghĩa:** thắt cổ chai của lô lớn là chọn top-K trên CPU.
- **Lọc ngưỡng trên card (đã làm).** Card lọc mục đạt ngưỡng, chỉ kéo các mục đó về (tối đa 4 mỗi luồng; hàng tràn thì tính lại đủ). Lô 256 câu, 100k bản ghi: 307 -> 57 ms (CPU thuần 171 ms); lô 32: 36 -> 6,5 ms; câu lẻ không đổi. Khớp CPU, có test tràn. Giới hạn: ngưỡng quá thấp làm tràn nên chậm hơn; ngôn ngữ kernel không có phép chia nguyên. (Nguồn: results/transfer.md phần 2, bench/transfer_bench.py, tests/test_store.py HitsTest.)

## So với Redis (2026-12-13)
- **Nguồn:** results/redis.md, results/redis.json, bench/redis_bench.py.
- **Cách đo:** Redis 8 (docker `redis:8`, Docker Desktop/WSL2 trên Windows 11), chỉ số FLAT và HNSW (M=16, EF_CONSTRUCTION=200, EF_RUNTIME=100), cosine; 20.000 bản ghi × 3 vector 1024 chiều, seed 7, 100 câu hỏi đi 2 bước (24 lần KNN mỗi câu), lệnh `OPENBLAS_NUM_THREADS=6 python bench/redis_bench.py 20000`.
- **Kết quả:** synGraph (bảng tính sẵn) 0,12 ms/câu; Redis HNSW 29 ms (thời gian máy chủ) / 155 ms đầu-cuối; Redis FLAT 173 / 353 ms. Cả ba cùng tập kết quả với quét NumPy (100/100).
- **Phát hiện / bẫy:** mạng Docker Desktop trên Windows cộng ~6 ms mỗi lần gọi; phải lấy thời gian máy chủ từ `INFO commandstats` mới so được công bằng. Redis 8 trả FT.SEARCH dạng từ điển (RESP3) với redis-py. Lợi thế của synGraph đến từ việc tính sẵn quan hệ (đổi lấy thời gian dựng/cập nhật bảng), không phải từ việc tìm một câu nhanh hơn.
- **Chưa đo:** ≥100k bản ghi, lọc quyền, nhiều khách, Redis native Linux, Neo4j.

## Định vị và nguyên tắc thiết kế cho bản hoàn chỉnh (2026-12-13, giả thuyết, chưa đo)
- **Nguồn:** docs/LO_TRINH.md.
- **Định vị:** không cạnh tranh ở "tìm vector giống nhất" (Milvus có CAGRA trên GPU, Qdrant lọc thuộc tính mạnh); cạnh tranh ở câu hỏi "hạt giống vector + đi nhiều bước theo quan hệ mờ + trạng thái theo thời gian".
- **Nguyên tắc đề xuất:** (1) ba tốc độ dữ liệu: vector bất biến, cạnh theo lô, trạng thái nóng trong RAM/VRAM; (2) ghi theo lô trên card biến N lần quét thành một phép nhân ma trận (số tham chiếu: 512 câu / 100k bản ghi 146 ms ≈ 0,3 ms/bản ghi so với 9,2 ms làm lẻ, results/gpu.md); (3) lọc nhiều tầng có cận sai số để giữ kết quả chính xác; (4) bảng K láng giềng cùng trường dùng luôn làm chỉ mục tìm hạt giống (giống cách CAGRA khởi đầu từ đồ thị kNN); (5) lớp trạng thái: suy giảm tính lười, va chạm nhiều luồng chạy chung một lần gọi card, trọng số học có trần/phiên bản.
- **Cửa chặn đầu tiên:** đo tỷ trọng thời gian duyệt chuỗi trong ứng dụng đầu tiên thật; nếu nhỏ, không mở rộng.

## Ghi theo lô (2026-12-13)
- **Nguồn:** results/batch_write.md, results/batch_{cpu,cuda,cuda_20k}.json, bench/batch_write_bench.py, tests/test_batch.py, tests/crash_batch_writer.py, docs/GHI_THEO_LO.md.
- **Cách đo:** kho bền ép đĩa thật, seed 7, k=16, 3 lần lặp xen kẽ thứ tự, trung vị; i5-13600K, RTX 4070 (driver 610.88), `OPENBLAS_NUM_THREADS=6`; chỉ tính các lần upsert.
- **Kết quả:** 5.000 bản ghi × 256 chiều, lô 128: thêm mới nhanh 7,4 lần, sửa 3,6 lần (CPU); CUDA 7,0 / 4,2 lần. 20.000 × 1024, lô 256 (CUDA): 5,9 / 4,6 lần. Điểm cạnh khớp ghi lẻ (lệch ≤ 6,6e-7).
- **Phát hiện:** lợi đến từ ép đĩa một lần và tính cạnh theo khối; ở quy mô nhỏ CUDA không nhanh hơn CPU. Không phải giao dịch tất cả-hoặc-không. Windows hạ tốc độ tiến trình nền làm số đo dao động nên phải đặt chế độ hiệu năng.
- **Chưa đo:** một triệu bản ghi, ghi lô song song với đọc.

## Thuật toán riêng chạy trên card (2026-12-13)
- **Nguồn:** docs/THUAT_TOAN_RIENG.md, results/algorithm.md, bench/algorithm_bench.py, tests/test_algorithm.py, syngraph/algorithm.py.
- **Nguyên tắc:** kho không cố định thuật toán; người dùng viết kernel SynBit và chạy trên vector, mặt nạ sống và trạng thái nóng đang nằm sẵn trên card. Cùng mã chạy bằng bộ chạy CPU của SynBit làm bản đối chiếu; bố cục vector theo cột (`i*stride+t`) giống nhau ở hai đường nên kết quả giống từng bit.
- **Phát hiện / bẫy:** (1) ghi đè vector đang được ánh xạ trên card làm lệch bản sao, nên `Field` bị cấm ghi (kiểm bằng danh sách mảng bị ghi của chương trình); (2) lỗi chạy của CPU là `ValueError`, của card là `RuntimeError`: gói về một loại `AlgorithmFault`; (3) `EdgeStore.state()` đã dùng cho bản chụp nên bộ nhớ nóng đặt tên `hot_state`; (4) không đặt SYNBIT_PATH thì các bài kiểm card bị bỏ qua lặng lẽ (90 bài so với 118).
- **Bài học từ kiểm tra độc lập (2026-12-13):** một phiên kiểm riêng viết ~10 đoạn thử vào cơ chế này và tìm ra lỗi mà bộ kiểm của chính tác giả (118 bài) không bắt được, vì đều ở đường hiếm: (1) cấp phát vùng đệm thất bại giữa chừng để lại con trỏ đã giải phóng trong bảng đệm, nên mọi lần chạy sau và cả `GpuCompute` mới đều hỏng (`CUDA error 700`); gốc là thứ tự "giải phóng rồi mới cấp phát", sửa bằng bỏ mục khỏi bảng trước; (2) nhiều kho dùng chung một compute: dòng "đã sửa" của kho này đổ sang bản sao của kho kia (`IndexError`; chỉ xảy ra khi việc đồng bộ sau thao tác xóa không chạm trường đó, nên phụ thuộc dữ liệu); (3) mở kho thứ hai làm đóng `State` của kho thứ nhất; (4) mảng NumPy chỉ đọc làm CPU lỗi còn card thì không; (5) bộ chạy đã nạp không bao giờ bị bỏ; (6) đọc `State` khi kernel đang chạy thấy giá trị giữa chừng (CPU). Nguồn: tests/test_algorithm.py (7 bài mới, đã thấy thất bại trước khi sửa, trừ bài kho-dùng-chung `another_store` luôn qua với dữ liệu thử vì lỗi phụ thuộc dữ liệu; bài `not_mirrored` tái hiện nó ở mức compute), syngraph/compute.py, syngraph/durable.py, syngraph/algorithm.py. Cách mô phỏng hết bộ nhớ: **không** xin bộ nhớ lớn thật (Windows + CUDA cam kết bộ nhớ máy chủ trước khi báo lỗi); thay `gpu.alloc` bằng hàm ném `CudaError` khi kích thước > 1 GiB. Chưa sửa: bit NaN khác nhau giữa CPU và card (nằm ở SynBit).
- **Vòng kiểm thứ hai (2026-12-13):** phiên kiểm độc lập thứ hai xác nhận 6 sửa trên và tìm thêm lỗi ở chỗ dùng **chung compute giữa hai luồng**: khóa riêng mỗi kho không đủ vì hai kho cùng một card dùng chung bộ đệm tạm, nên chạy chen nhau ra `CUDA error 700` và `State` bị đọc/giải phóng giữa lúc kho khác chạy kernel. Sửa: một khóa cho mỗi compute (`compute.lock`) mà mọi kho dùng nó cùng giữ. Cũng sửa: số nguyên NumPy làm số luồng làm card lỗi `ArgumentError`; tham số kernel bị cắt/đổi lặng lẽ (`1.5`→1, `2**40`→0, `None`→NaN). Bài học: lỗi cấp phát và đồng thời chỉ lộ khi có người cố tình phá từ ngoài; 125 bài kiểm viết cùng lúc với mã không thấy. Nguồn: tests/test_algorithm.py (4 bài mới, đã thấy thất bại trước khi sửa), results chưa đổi. Giới hạn: hai kho dùng chung compute chạy lần lượt, không song song; `Runner.close` của SynBit không gỡ module (~41 KB/bộ chạy).
- **Số đo:** 1 triệu bản ghi × 256 chiều, hai kernel (tích trong + cập nhật suy giảm): card ~5,6 ms, bộ chạy CPU đối chiếu ~8 s, giống từng bit; số trên card dao động mạnh vì dùng chung.

## Phần cứng máy biên thử: SSD và VRAM (2026-12-14, chưa có bản đưa vào dự án)
- **Phương pháp.** Đọc ngẫu nhiên 4 KB (4.000 lần) và 64 KB (2.000 lần), đồng bộ, một luồng, trên tệp 2 GiB; mở tệp bằng `FILE_FLAG_NO_BUFFERING` để bỏ bộ nhớ đệm của Windows. Bộ đệm nằm trong chính ổ thì vẫn có thể ảnh hưởng số đo. Máy: Windows 11, Core i5-13600K, RAM 48 GB, RTX 4070 12 GB, driver 610.88.
- **Số đo.**
  - NVMe Samsung 512 GB (C:): 4 KB ~97 µs trung bình, p99 154 µs, ~10.300 IOPS; 64 KB ~143 µs, ~459 MB/s.
  - NVMe WD SN570 1 TB (H:): 4 KB ~108 µs, p99 214 µs, ~9.300 IOPS; 64 KB ~168 µs, ~389 MB/s.
  - VRAM lúc đo: 8.562 MiB trống trên 12.282 MiB (nvidia-smi); mức trống thay đổi khi phiên khác dùng card.
- **Ý nghĩa.** Một lần đọc ngẫu nhiên ~0,1 ms, nên một chuỗi nhảy nối tiếp 1.000 bước mất ~0,1 s. Cần gom đọc song song mới đủ nhanh.
- **Nguồn:** phép đo một luồng này dùng một script tạm (đã xóa); phép đo nhiều luồng ở mục dưới thay thế nó và nằm trong bench/.

## Đọc đĩa song song (2026-12-14)
- **Cách đo:** `bench/disk_read_bench.py <thư_mục> 2 <json>`: tệp ngẫu nhiên 2 GiB, `FILE_FLAG_NO_BUFFERING`, khối 4 KB (16.000 lần) và 64 KB (8.000 lần) chia cho 1–32 luồng, mỗi luồng một tay cầm tệp; trung vị 3 lần. Cùng máy như trên.
- **Số đo:** 4 KB: 1 luồng 7,7–11,0 nghìn lần/giây → 8 luồng 52,6–60,0 nghìn (5–7 lần); dừng tăng sau 8 luồng. 64 KB: 1 luồng 405–467 MB/s → 16 luồng 3,06–3,56 GB/s. Nguồn: results/disk_read.md, results/disk/disk_read_{C,H}.json.
- **Giới hạn:** mức trần 4 KB có thể do chương trình đo bằng Python (ctypes + GIL), chưa đối chiếu bằng công cụ C (fio/diskspd).
- **Hệ quả thiết kế:** bảng cạnh trên đĩa (khi làm) phải gửi mọi lần đọc của một bước duyệt cùng lúc (≥ 8 yêu cầu chờ) và gom dòng của một nút thành khối liền.

## Thuộc tính và lọc `where` (2026-12-14)
- **Cách làm:** mỗi bản ghi ≤ 32 thuộc tính, giá trị là chuỗi hoặc số nguyên (|x| ≤ 2^53; không nhận số thực, không nhận bool). Mỗi tên thuộc tính có một mảng mã số nguyên theo dòng (-1 = không có) và một từ điển giá trị → mã; `where` dựng mặt nạ dòng bằng `np.isin`, rồi AND với mặt nạ `allowed_keys` và mặt nạ dòng sống. Dùng chung đường lọc cho search, search_many, expand, expand_many.
- **Bền:** nhật ký thêm hai loại bản ghi (PUT kèm thuộc tính = 3, chỉ đổi thuộc tính = 4); PUT không đổi thuộc tính vẫn ghi loại 1 như cũ. Bản chụp lưu thuộc tính. Định dạng kho giữ version 1 (kho cũ mở được; mã cũ không đọc được loại bản ghi mới).
- **Bẫy:** Python coi `1 == True` và `1 == 1.0`, nên từ điển giá trị → mã sẽ gộp chúng: vì vậy cấm bool và số thực (tests/test_attributes.py `test_python_equal_values_stay_distinct`).
- **Kiểm:** tests/test_attributes.py (21 bài, gồm phục hồi sau sự cố, bản chụp cũ, nhiều luồng), tests/test_server.py.

## Toàn vẹn dữ liệu: mã kiểm, mô phỏng mất điện, sao lưu nóng (2026-12-14)
- **Mã kiểm:** CRC32 từng dòng vector, cập nhật mỗi lần ghi, lưu vào bản chụp; mở lại so mọi dòng đang dùng. Dòng trống hoặc ngoài bản chụp không bị so (tránh báo nhầm; nhật ký giữ đủ vector để chạy lại). Nguồn: syngraph/vectors.py, tests/test_integrity.py `ChecksumTest`.
- **Mô phỏng mất điện (không phải rút điện thật):** dựng lại hậu quả có thể xảy ra rồi mở kho: cắt nhật ký ở mọi byte đầu/cuối và mỗi 13 byte của bản ghi cuối; đuôi nhật ký 1/7/4096 byte số 0; trang tệp vector ngoài bản chụp thành 0 hoặc rác; bản chụp tạm dở; 6 vòng mất điện liên tiếp khi đang phục hồi. Kết quả đều khớp mô hình và khớp dựng lại từ đầu. Nguồn: tests/test_integrity.py `PowerLossTest`.
- **Bẫy Windows:** thay tệp bản chụp (`os.replace`) đôi khi lỗi PermissionError vì trình quét nền giữ tệp đích; sửa bằng thử lại tối đa 20 lần × 50 ms rồi báo lỗi thật, chỉ trên Windows. Nguồn: syngraph/files.py `replace_over`, tests/test_integrity.py `ReplaceOverTest`.
- **Sao lưu nóng:** chụp một bản, chép bản chụp và phần tệp vector đang dùng, ép đĩa, ghi meta.json cuối cùng; bản dở không có meta.json nên bị từ chối khi mở. Máy chủ chỉ sao lưu vào `backup_dir` cấu hình sẵn, tên là một cấp thư mục. Nguồn: syngraph/durable.py `backup`, server/app.py, tests/test_integrity.py `BackupTest`, tests/test_server.py.

## Duyệt nhiều tập hạt giống (2026-12-14)
- **Số đo (kết quả âm):** 20.000 × 1024, 512 tập × 5 hạt giống: `expand()` lặp 0,169 s, `expand_many()` 0,176 s, giống hệt. Bảng cạnh trong RAM đã rẻ nên nhớ tạm không giúp. Giữ lại để gộp yêu cầu HTTP (`POST /expand/batch`), phần lợi đó chưa đo. Nguồn: bench/expand_many_bench.py, results/expand_many.md.

## Tìm nhiều câu hỏi theo lô (2026-12-14)
- **Cách làm.** `search_many()` mặc định giống `search()` từng bit: trên CPU gọi từng câu, trên card tính cả lô một lần (card cho điểm giống hệt ở mọi cỡ lô; xem mục so sánh với Neo4j/Milvus cuối tệp). Với `fast=True` nó tính điểm cả lô bằng một phép nhân ma trận rồi chọn kết quả cho từng câu.
- **Số đo (CPU, Windows 11, i5-13600K):** 20.000 bản ghi × 1024 chiều, 512 câu hỏi, trung vị 3 lần: vòng lặp `search()` 2,85 s; `search_many()` mặc định 4,11 s (chậm hơn vòng lặp, do chi phí gọi lặp lại, chưa tối ưu); `fast=True` 0,278 s, nhanh 10,3 lần so với vòng lặp, khóa kết quả giống hệt. Nguồn: bench/search_many_bench.py → results/search_many.json.
- **Vì sao có cờ `fast`:** nhân theo lô làm tròn số thực khác nhân từng câu (lệch khoảng 1e-7 ở độ giống). Theo nguyên tắc của dự án, thay đổi kết quả chỉ được là tuỳ chọn lúc chạy, nên mặc định giữ nguyên bit. Kiểm thử so khóa đúng thứ tự, độ giống lệch tối đa 1e-6 cho đường `fast`. Nguồn: tests/test_search_many.py.
- **Trên card (đo 2026-12-14):** 100.000 × 128, lô 100 câu: 0,078 ms/câu (mặc định) và 0,072 (`fast=True`), khóa và độ giống trùng hoàn toàn.

## Giống từng bit giữa nơi ghi, máy dự phòng và chạy lại sau sự cố (2026-12-14)
- **Kết quả âm ban đầu:** người kiểm tra độc lập thấy máy dự phòng lệch máy chính dù cùng máy, cùng mã; chạy lại nhật ký sau sự cố ở bản trước cũng lệch (160/160 bản ghi có kết quả duyệt khác).
- **Ba nguyên nhân (float32 + BLAS):** (1) ghi lô tính ma trận × ma trận, chạy lại từng bản ghi làm tròn khác; (2) bản ghi rơi vào dòng khác (dòng đã xoá được dùng lại theo thứ tự khác), vị trí dòng ảnh hưởng làm tròn và thứ tự khi bằng điểm; (3) nới số dòng trước khi thao tác chạy đưa thêm một cột vào phép nhân, lệch 1 bit.
- **Sửa:** nhật ký ghi cả lô là một bản ghi, kèm số dòng của từng bản ghi; chạy lại đặt đúng dòng đó và chỉ nới bảng đúng lúc như nơi ghi. Sau sửa: 0 khác biệt (dim 384, CPU, Windows 11, i5-13600K, OpenBLAS 6 luồng). Chưa kiểm giữa CPU và card, hay giữa hai máy khác số luồng BLAS. Nguồn: syngraph/durable.py `_replay`, syngraph/store.py `place_next`, tests/test_bits.py.

## Thử hướng cải tiến trên 100 nghìn vector thật (2026-12-14, chưa đưa vào kho)
- **Cách đo:** 100.000 vector Cohere × 768, ngưỡng 0,8, K=16, CPU i5-13600K (6 luồng), máy không rảnh; 200 bản ghi mẫu so với quét toàn bộ. Lệnh: `python bench/improve_probe.py --data <thư mục cohere>`. Chạy 2 lần: tỉ lệ giữ cạnh giống hệt, thời gian dao động.
- **Giảm sót cạnh:** `probes=8` giữ 88,6% cạnh (27-34 s); `probes=16` giữ 94,4% (37-38 s); `probes=8` + 1 vòng xét lang giềng của lang giềng 95,2% (thêm 24-29 s), 2 vòng 96,9% (thêm 25-44 s nữa). Vòng vét viết bằng Python thuần, chưa tối ưu. Tăng `probes` là cách rẻ nhất; vòng vét chỉ đáng khi cần trên 95%.
- **Sửa một bản ghi:** 47-56 ms, khoảng 60% là tính lại các danh sách bị cắt từng chứa bản cũ (trung bình 5,2, nhiều nhất 40), 40% là một lần quét cho bản mới. Vì vậy giữ thêm vài lang giềng dự phòng **nhiều nhất** cũng chỉ bỏ được phần 60% đó; phần còn lại cần gom lô hoặc quét gần đúng (đổi kết quả nên chỉ được là tuỳ chọn). Chưa đo ở 1 triệu.

## Chạy trên Linux, giới hạn kiểu máy biên (2026-12-14)
- **Đã thử:** bản ở commit bfa9fcb trong container `python:3.12-slim`, linux/amd64, `--cpus 4 --memory 4g`, `OPENBLAS_NUM_THREADS=4`: 198 kiểm thử đạt, 24 bỏ qua (cần card hoặc MLX). Lệnh: `git archive HEAD | docker run --rm -i ... 'tar x && pip install -e . && python -m unittest discover -s tests'`. Chỉ kiểm tính đúng, không phải đo tốc độ (dữ liệu nhỏ, CPU là i5-13600K).
- **Chưa thử:** ARM (lần chạy arm64 giả lập báo `exec format error`, máy chưa có bộ giả lập), Jetson hay máy biên thật, card khác RTX 4070, một triệu bản ghi trong 4 GB RAM.

- **Sau khi thêm ví dụ và cấu hình kiểm thử nhiều máy (cùng ngày):** `python:3.11-slim` (bản Python thấp nhất được nhận) 201 kiểm thử đạt, 24 bỏ qua; máy Windows đủ SynBit và mlx-cpu 245 đạt. `.github/workflows/test.yml` (Linux x86/ARM, Windows, macOS + MLX) **chưa chạy lần nào** cho tới khi được đẩy lên GitHub.

- **Biểu đồ trong README** (`docs/images/chart_*.svg`) sinh từ `results/redis.json`, `scale_1m.json`, `gpu.json` bằng `python bench/make_charts.py`; thanh tỉ lệ tuyến tính. Hai ảnh `.jpg` là hình minh họa do mô hình tạo ảnh vẽ, không phải dữ liệu.

## Một triệu bản ghi thật (2026-12-14)
- **Thiết lập:** 1.000.000 × 768 (Cohere), một quan hệ, K=16, ngưỡng 0,8, dựng bảng `Ivf(probes=8, seed 0)`, i5-13600K (6 luồng), RTX 4070 đang bận ~95% (số thời gian nhiễu). Lệnh và bảng đầy đủ: results/scale_1m.md, results/scale_1m.json, bench/scale_1m_bench.py.
- **Số chính:** nạp + dựng 877 s; bảng 135 MB so với 3,07 GB vector; duyệt 2 bước 0,12 ms (bằng ở 20k, tức không phụ thuộc cỡ kho); tìm chính xác 231 ms CPU / 118 ms card (khớp đáp án công bố 100%); sửa một bản ghi 426 ms CPU / 154 ms card.
- **Kết quả âm:** bảng dựng gần đúng chỉ giữ 83% cạnh thật; chỉ mục cụm trong RAM đạt 82,5% top-10 ở probes=8 (21 ms), 98% ở probes=64 (123 ms, không hơn quét chính xác trên card).
- **Ngưỡng phụ thuộc mô hình nhúng:** cặp ngẫu nhiên đạt cosine ≥0,6/0,65/0,7/0,75/0,8 là 99/90/62/23/3,4% trên bộ này; hằng số ngưỡng không mang sang được giữa các mô hình. Nguồn: đo bằng NumPy trên base.npy lúc chọn tham số cho bench/scale_1m_bench.py.
- **Ablation đường ghi:** lọc trước bằng NumPy các danh sách đã đầy (`EdgeStore._beaten`) giữ kết quả y hệt; 20k bản ghi, ngưỡng 0,7: 10 lần sửa 1,14 s → 0,2 s (đo bằng cProfile). Nguồn: syngraph/store.py.

## Quan hệ khai báo, đường đi, phân quyền, máy dự phòng (2026-12-14)
- **Một đường duyệt cho hai loại cạnh:** cạnh tính sẵn theo độ giống và liên kết khai báo đi chung một hàm duyệt; đường đi chỉ ghi khi được hỏi nên đường mặc định không đổi (ở 1 triệu: 0,119 ms so với 0,129 ms khi kèm đường đi). Nguồn: syngraph/traverse.py, syngraph/store.py `_walk`.
- **Phạm vi áp lên mọi nút của đường duyệt**, không chỉ kết quả cuối, nên đường đi không lộ bản ghi ngoài quyền; kiểm quyền và thao tác chạy trong cùng một lượt của luồng kho. Nguồn: server/access.py, server/app.py, tests/test_access.py.
- **Sao chép bằng chính nhật ký:** máy dự phòng hỏi theo (số thứ tự, CRC32 nối chuỗi có khởi đầu ngẫu nhiên); phát hiện được hai lịch sử cùng độ dài mà khác nội dung; không tự xoá dữ liệu khi lệch. Chưa đo độ trễ và thông lượng sao chép. Nguồn: syngraph/durable.py `changes`, server/replica.py, tests/test_replica.py.
- **Bẫy Windows:** đổi tên thư mục vừa chép bị PermissionError chập chờn dù mọi tệp của mình đã đóng (tắt gc rồi đổi tên ngay sau `close()` vẫn được), nên nghi trình quét nền. Sửa bằng `replace_over` thử lại tối đa 10 s. Nguồn: server/replica.py `prepare`.

## Đường ghi và đường duyệt chạy trên card (2026-12-14)
- **Nguyên tắc:** đặt dữ liệu lên card một lần, chỉ gửi phần đổi (nhật ký sửa của bảng cạnh, so mặt nạ theo từ 8 byte), chỉ kéo về mục đạt ngưỡng (kernel hai lần chạy: đếm → cộng dồn trên CPU → ghi, vì SynBit `ATOMIC_ADD` không trả giá trị cũ). Mỗi kernel có bản đối chiếu NumPy, so bit-giống kể cả khi hòa điểm. Nguồn: syngraph/card_write.py, card_top.py, card_walk.py, tests/test_card_write.py, tests/test_card_walk.py, tests/test_edge_log.py.
- **Phương pháp đo:** RTX 4070 (driver 610.88), i5-13600K, Windows 11, Python 3.14.5, NumPy 2.5.5; dữ liệu cụm của bench/card_walk_bench.py (seed 1), K=16, ngưỡng 0,8; trung vị nhiều lần; card dùng chung nên lệch vài chục %. Lệnh: `python bench/card_write_bench.py N --dim 128`, `python bench/card_walk_bench.py 200000 --dim 768`. Kết quả: results/card_write_{100k,300k,1m}.json, results/card_write.md, results/card_walk_200k.json, results/card_walk.md.
- **Số chính:** 1M × 128: xóa 19,5 → 6,3 ms, sửa 20,0 → 10,0 ms, lô 256 bản ghi 0,91 → 0,34 s; duyệt 2 bước lô 1.000 tập 115 → 18 ms (200k × 768). Dựng bảng chính xác trên card 100k × 768: 18,1 → 9,3 s sau khi đổi kernel tính điểm sang ô 8×8 (1,0 → 2,8 TFLOP/s ở lô 64, 3,3 ở lô 512), tránh cạnh bị sót của cách gần đúng (83% cạnh giữ lại ở 1M).
- **Kết quả âm:** (1) thêm một bản ghi lẻ trên card chậm hơn CPU ở mọi cỡ (1M: 7,9 vs 4,4 ms) vì ~8 lần gọi card mỗi lần, mỗi lần ~30 µs khởi chạy + ~8 µs kéo về; (2) 100k bản ghi: card không lợi cho xóa/sửa (4,6 vs 3,8 ms); (3) một lệnh `expand` lẻ trên card không nhanh hơn CPU (0,5 vs 0,11 ms); (4) với `paths=True`, giải mã bằng Python từng dòng chiếm 1,6 s trong 2,6 s ở lô 10.000, vectorize còn lợi 1,5 lần vì dựng từ điển đường đi vẫn ở Python.
- **Bẫy:** kernel ít luồng bị chờ bộ nhớ (196 luồng mất 4,6 ms, ≥ 16.000 luồng mất 1,5 ms); SynBit tối đa 8 mảng mỗi kernel; quên `table.touch()` làm bản sao card cũ; quét `stamps` 1M dòng tốn 1,2 ms mỗi lần hỏi "dòng nào đổi" nên cần nhật ký sửa.
- **Kiểm đột biến:** đảo `last < added`, bỏ kiểm `cut`, đổi `!= added`, đổi `j = 0` → `j = 1` trong kernel: cả 4 làm test thất bại. Chưa đo: card khác, nhiều card, 1M × 768 dựng chính xác.
- **Kiểm độc lập (2026-12-14):** một phiên kiểm riêng chạy ~11 đoạn thử (kho 1..70k dòng, mặt nạ đổi 7/8/9 đoạn, nhật ký sửa bị cắt, `expand_many` có câu xin tính thêm, mở lại kho bền): card trùng từng bit với CPU. Ba lỗi nhỏ đã sửa và có test: mặt nạ không liên tục làm `.view()` hỏng (`differences`), `touch(-1)` lệch nhật ký so với `stamps`, vị trí int32 tràn khi `quan hệ × dòng × (2K+1) ≥ 2^31` (nay tự lùi về CPU: `CardWalker.fits`). Nguồn: tests/test_edge_log.py, tests/test_card_write.py. Bộ kiểm toàn bộ: 313 bài đạt (Windows, có card); `tests/test_failover.py` của phiên khác thỉnh thoảng hỏng một bài do thời điểm (1/3 lần chạy), chạy lại thì đạt.
- **Gộp lần gọi card của một lần thêm lẻ (2026-12-14, `syngraph/card_write.py` `_COLLECT`, `syngraph/compute.py` `SparseScores`):** sau khi tính điểm trên card, một kernel gom: mỗi luồng giữ ≤ 4 mục ≥ ngưỡng vào MỘT bộ đệm (cùng bộ đệm truyền hai lần, kiểu u32 và f32), kéo về một lần; luồng tràn thì câu đó quay về kéo cả hàng. Thêm lẻ 1M × 128: kéo cả hàng 4,87 ms → gom gọn 2,44 ms (lọc hết trên card 8,32 ms); 300k: 1,92 → 1,57; 100k: 1,14 → 1,27 (không lợi, nên ngưỡng mặc định 200.000). Lô 256 bản ghi ở 1M: 0,889 → 0,386 s. Nguồn: results/card_write_sparse_{100000,300000,1000000}.json, lệnh `python bench/card_write_bench.py N --dim 128`; máy đo nhiễu vài chục phần trăm giữa các lần chạy. Kiểm bit-giống: tests/test_card_write.py::test_collecting_only_hits_matches_dense_host_scores (ngưỡng thấp ép tràn).
- **Lô nhỏ mất oan 22 ms (2026-12-14, `syngraph/compute.py` `Compute.holders`):** `upsert_many` lô 2 bản ghi ở 300k × 128 mất 27 ms ở mọi chế độ (kể cả CPU) vì bước "ai giữ dòng bị bỏ" quét cả bảng cạnh dù không có dòng nào bị bỏ (lô toàn bản ghi mới). Tìm ra bằng cProfile (tệp thử nằm ngoài kho). Sau sửa: lô 2/4/7 = 5,2/7,7/10,5 ms (trước 27/30/33). Bài học phương pháp: phí cố định của đường lô nhỏ phải đo bằng profile, không đoán là do phí gọi card. Nguồn: results/card_write_small_300000.json, `python bench/card_write_bench.py 300000 --dim 128`; kiểm: tests/test_card_write.py::test_batch_of_only_new_records_has_no_holders_to_repair.

## So sánh công bằng với Neo4j và Milvus, và lỗi tìm theo lô tìm ra từ đó (2026-12-14)
- **Phương pháp.** Dự án đo riêng `H:\synGraph-compare` (README ở đó): cùng dữ liệu tổng hợp có cụm 100k × 128, cùng 1000 câu hỏi, hạt giống 1; đáp án chuẩn (kNN chính xác, đồ thị ≥ 0,8, phép duyệt 2 bước) tính bằng NumPy độc lập cả ba hệ thống; mỗi hệ thống làm theo cách tự nhiên (Neo4j: cạnh SIM dựng sẵn + Cypher; Milvus: không có đồ thị nên duyệt bằng nhiều lần tìm; synGraph: expand). Đo p50/p95/p99 sau khởi động, lô 100, 8 luồng, ghi, bộ nhớ; chấm đúng riêng (recall, giống đáp án chuẩn). Máy: RTX 4070 driver 610.88, i5-13600K, Windows 11, Docker Desktop (Neo4j 5.26, Milvus 2.6.22, giới hạn 6 GB mỗi cái), Python 3.14.5, NumPy 2.5.5. Lệnh: `python -m compare.run --kind clustered --n 100000 --dim 128 --systems ... --walks 300 --threads 8`. Kết quả đầy đủ: results/compare_neo4j_milvus.md.
- **Kết quả chính.** Duyệt đồ thị 2 bước: synGraph GPU 0,115 ms/lần, Neo4j 2,63, Milvus HNSW 15,3, FLAT 68; cả bốn đều khớp đáp án chuẩn 100%. Tìm vector: Neo4j recall 0,897 còn lại ≥ 0,999. Thêm lẻ: synGraph 1,2 ms, Milvus ~5, Neo4j 21 (Neo4j chưa phải duy trì cạnh ngược nên số này còn có lợi cho Neo4j).
- **Lỗi hiệu năng tìm ra:** `EdgeStore.search_many` mặc định gọi card từng câu dù điểm của nhân card giống hệt từng bit bất kể cỡ lô (đo: 50 câu, khóa và điểm trùng hoàn toàn). Lô 100 câu: 124 → 7,4 ms (804 → 13.473 câu/giây), kết quả không đổi. Cách sửa: thuộc tính `batch_bit_exact` của máy tính (True chỉ cho card; CPU BLAS lệch ~1e-7 theo cỡ lô nên vẫn từng câu, muốn nhanh phải `fast=True` theo nguyên tắc "đổi kết quả chỉ là tuỳ chọn lúc chạy"). Kiểm: tests/test_card_write.py::test_search_many_scores_whole_batch_on_card_with_identical_bits. Bài học phương pháp: so với hệ khác mới lộ chỗ mặc định "an toàn" tốn gấp 16 lần mà không đem lại gì.
- **Kết quả âm tính.** (1) "CPU không ổn định" (9,6 ms, p95 26) lần đo đầu không tái hiện khi chạy lại (3,57 ms, p95 5,2): nhiễu máy, không phải mã; nhân ma trận chiếm 2,6 trong 3,9 ms. (2) Chọn top-k bằng `where` + `partition` toàn hàng thay vì gom chỉ số: nhanh hơn 0,3 ms khi 90% mục đạt ngưỡng nhưng chậm hơn 30 lần khi ít mục đạt (0,7 vs 0,024 ms) — bỏ. (3) Tìm lẻ trên card còn ~1,2 ms cố định (profile: 4 lần chạy nhân, 4 đồng bộ, 7 lần tải về); chưa tối ưu. (4) 8 luồng đồng thời trên card bị khoá tuần tự (~650–700 câu/giây), chưa gộp lô giữa các luồng.
- **Giới hạn.** Một máy, dữ liệu tổng hợp (1M/768 chiều/HTTP/Milvus GPU/Neo4j chỉnh chỉ mục đã đo sau, xem mục 2026-12-16 cuối tệp); synGraph chạy cùng tiến trình nên không tính phí mạng.

## Gom yêu cầu đồng thời trong máy chủ: tìm trên card và ghi lẻ (2026-12-14)

- **Nguyên tắc.** Máy chủ xử lý một thao tác một lúc trên một luồng kho; khi nhiều người gọi, thông lượng không tăng, chỉ xếp hàng dài hơn. Gom những việc đã xếp hàng sẵn (không chờ thêm) thành một lượt: các câu tìm thành một lượt tính trên card (kết quả giống từng bit với tính từng câu), các lần ghi lẻ (tối đa 64) thành một lần ép đĩa, mỗi bản ghi vẫn là một dòng nhật ký riêng. Người đọc không bị giữ trong lúc chờ đĩa và chỉ thấy bản ghi sau khi nó đã xuống đĩa. (Nguồn: server/app.py, syngraph/durable.py, tests/test_grouping.py)
- **Phương pháp.** Bộ đo `bench/concurrency_bench.py`, 20.000 bản ghi × 2 vector 384 chiều, K=16, seed 0, 5 giây/ô, 1/4/16/64 người gọi; xen kẽ bản cũ (bản chép) và bản mới, 3 vòng, lấy số giữa; chờ tải CPU < 20% trước mỗi ô. Windows 11, i5-13600K, card NVIDIA, Python 3.14.5, NumPy 2.5.5, OPENBLAS_NUM_THREADS=6. Dữ liệu thô: results/concurrency_ab/; bảng: bench/concurrency_ab_table.py; diễn giải: results/concurrency.md.
- **Kết quả.** Tìm trên card, 64 người gọi: 1344 → 3087 yêu cầu/giây, p50 46,9 → 20,6 ms. Ghi lẻ, 64 người: cuda 267 → 627, cpu 210 → 312 bản ghi/giây. CPU search và một người gọi: không đổi. Không có yêu cầu lỗi.
- **Kết quả âm tính / đánh đổi.** (1) Trong tải lẫn đọc-ghi, độ trễ ghi xấu đi (p50 18,6 → 26,9 ms, p99 46,9 → 94,6 ms ở 16 người, cuda) vì mỗi lần ghi chờ nhóm; đổi lại đọc nhanh hơn (p50 12,8 → 7,8 ms). (2) Hai lượt đo đầu bị bỏ vì các phiên khác dùng máy nặng làm số dao động gấp đôi; chỉ số đo lúc tải CPU thấp mới dùng. (3) Một người gọi hưởng không gì: lợi ích chỉ có khi có nhiều người gọi cùng lúc.
- **Giới hạn.** Một máy, dữ liệu nhân tạo, 20.000 bản ghi, 3 vòng mỗi ô; chưa đo qua mạng thật và kho lớn hơn.

## Thuật toán đồ thị trên card, kho lớn hơn card, làm ấm có đọc trước (2026-12-15)
- **Nguyên tắc.** (1) Thuật toán đồ thị (PageRank, đường ngắn nhất, thành phần liên thông) chạy trên bảng cạnh K-láng-giềng đã tính sẵn; mọi kernel đọc theo CSR ngược với thứ tự cố định nên không cần cộng nguyên tử và kết quả giống từng bit giữa card và SynBit-CPU; số nguyên chính xác, PageRank float32 lệch ~1e-11 so với float64 tham chiếu. (2) Vector vượt bộ nhớ card được chuyển từng khối lên card và tính bằng đúng kernel cũ → giống từng bit với bản nằm sẵn. (Nguồn: syngraph/graph.py, syngraph/compute.py, tests/test_graph.py, tests/test_card_stream.py)
- **Phương pháp.** `bench/graph_bench.py`: bảng cạnh nhân tạo (K=16, 3/4 cạnh trong khu 64 dòng, 1/4 ngẫu nhiên; trọng số U[0,7;1); seed 7), PageRank 20 vòng tol=0, trung vị 5 lần sau 1 lần nóng. `bench/stream_bench.py`: 500.000×384 float32 (732 MB), ngân sách vector ép 183 MB, tìm top-10, trung vị 5 lần. i5-13600K, RTX 4070, Windows 11, Python 3.14.5, NumPy 2.5.5, OPENBLAS_NUM_THREADS=6. Nguồn thô: results/graph_100k.json, results/graph_1m.json, results/graph_order.json, results/stream.json; diễn giải: results/graph.md, results/stream.md.
- **Kết quả.** 1M nút, card so CPU(NumPy): PageRank 716 vs 6533 ms (9,1×), thành phần 38 vs 1522 ms (40×), đường ngắn nhất 11 vs 425 ms (38×). Dựng chỉ mục: khóa int64 gộp + argsort ổn định thay lexsort hai khóa → 7,6 s xuống 3,4 s cho 16 triệu cạnh, thứ tự y hệt (1M nút: 8,7 s → 2,5 s). Chuyển khối: 1 câu 164 ms, 16 câu 214 ms, giống từng bit với nằm sẵn (3,0 và 5,4 ms).
- **Kết quả âm tính / đánh đổi.** (1) Chuyển khối **chậm hơn CPU thuần** (CPU 37,8 và 123 ms): chép cả 732 MB qua PCIe mỗi lượt; giá trị là cùng bit chứ không phải tốc độ. (2) Bản đầu lật khối [dòng,chiều]→[chiều,dòng] trên máy chủ bằng NumPy: 1.460 ms vì ~0,5 GB/s; lật bằng kernel ngay trên card còn 164 ms (9×). (3) Đánh số nút lộn xộn làm PageRank trên card chậm 2,0× (684 → 1.390 ms ở 1M); đánh lại theo BFS khôi phục (744 ms) nhưng tốn 9,7 s một lần và không ảnh hưởng CPU; đồ thị thử nghiệm giãn nở nên BFS theo tầng chỉ khôi phục được thứ tự cũ; chưa đưa vào mặc định. (4) Ghi bảng cạnh qua memmap để chạy kho lớn hơn RAM bị bỏ vì phá ngữ nghĩa phát lại nhật ký và Windows không thay được tệp đang ánh xạ. (5) Không đo được làm ấm trên đĩa nguội (không xóa được bộ nhớ đệm tệp trên Windows nếu không có công cụ ngoài); prefetch chỉ có kiểm thử đúng/không đổi dữ liệu.
- **Giới hạn.** Một máy, dữ liệu nhân tạo; chưa đo đồ thị thật có hub (nút bậc rất cao làm một luồng kernel chạy lâu); ngân sách vector bị ép để mô phỏng kho lớn hơn card, chưa thử kho thật > 12 GB; chỉ mục dựng trên CPU (3,5 s ở 1M).

## Tìm lai, chấm nhiều vector, chia nhóm (2026-12-15)
- **Nguyên tắc.** (1) Nhiều vector mỗi bản ghi nằm liền nhau trong một ma trận chỉ ghi nối, đưa vào đường tính điểm như một trường vector thường nên dùng lại được bản sao trên card, chuyển khối và kiểm CRC; dọn rác bằng cách ghi sang tệp đời mới rồi mới xóa tệp cũ sau khi bản chụp xuống đĩa. (2) Louvain song song: mỗi lượt một nửa số nút (chọn bằng băm cố định) cùng chuyển, giữ cách chia có modularity cao nhất, cuối cùng tách nhóm không liên thông; trọng số làm tròn thành số nguyên nên NumPy và kernel cho nhãn giống hệt. (3) Tìm lai gộp theo thứ hạng (RRF) nên không phải quy đổi thang điểm; thống kê BM25 chỉ tính trên tập người hỏi được thấy. (Nguồn: syngraph/parts.py, community.py, textindex.py, hybrid.py)
- **Phương pháp.** `bench/ai_ops_bench.py`, seed 7; i5-13600K, RTX 4070 (driver 610.88), Windows 11, Python 3.14.5, NumPy 2.5.4. Số thô: results/ai_ops.json; diễn giải: results/ai_ops.md. Đối chiếu độ đúng: tests/test_parts.py (vòng lặp thẳng), test_hybrid.py (BM25 viết lại bằng Python thuần), test_community.py (modularity và Louvain tuần tự viết lại bằng Python thuần; đạt ≥ 93% modularity của bản tuần tự trên đồ thị ngẫu nhiên).
- **Kết quả.** MaxSim 100k×32×128: card 21 ms, CPU 716 ms (34×), 10k: 1,9 và 63 ms. Louvain 100k nút: 3,0 và 8,9 s; 1M nút: 28 và 120 s (4,3×), nhãn giống hệt. Tìm lai 100k: 26 ms.
- **Kết quả âm tính / bài học.** (1) Ngôn ngữ kernel SynBit nhận tối đa 8 mảng; kernel chia nhóm phải gộp bậc nút và tổng bậc nhóm vào một mảng. (2) Bản nén int8 chỉ chính xác trên ngưỡng nên không dùng được cho phép lấy lớn nhất của MaxSim; kho không có card tính trên vector gốc. (3) Đường CPU ban đầu chép cả ma trận mỗi câu hỏi (100k: 1,32 s); dùng thẳng khối liền nhau còn 0,7–0,8 s. (4) Ngưỡng dùng card cho chia nhóm đặt ban đầu 200.000 cạnh là đoán sai; đo lại thấy card đã lợi từ ~9.000 cạnh, đặt 20.000. (5) Card chỉ nhanh hơn NumPy 3–4× ở chia nhóm, ít hơn các thuật toán đồ thị khác: kernel tốn O(bậc²) mỗi nút và modularity còn tính trên máy chủ (~30% thời gian ở 100k).
- **Giới hạn.** Dữ liệu nhân tạo, một máy; chưa so với FAISS/PLAID/cuGraph/igraph/Lucene; CPU chia nhóm là NumPy một luồng.

### Gộp thêm yêu cầu: MaxSim chỉ lợi khi kho nhỏ (2026-12-15, đo thăm dò)

Nguồn: `python bench/maxsim_group_probe.py` (RTX 4070, 32 vector × 128 chiều mỗi bản ghi và mỗi câu, giữa của 9 lần; **card đang dùng chung với phiên khác**, nên chỉ xem như cỡ độ lớn).

| Bản ghi | Số câu | Từng câu (ms) | Gộp một lượt (ms) |
|---:|---:|---:|---:|
| 2.000 | 4 | 8,0 | 2,7 |
| 2.000 | 16 | 29,7 | 7,9 |
| 20.000 | 4 | 24,5 | 22,8 |
| 20.000 | 16 | 136 | 127 |

- Kho nhỏ: gộp nhanh hơn tới khoảng 3,7 lần. Kho 20.000: gần như không lợi (~7%), vì card đã bận tính chứ không phải mất phí mỗi lần gọi.
- Đây là chặn trên của chi phí: máy chủ chưa gộp `/search/parts` và `/search/hybrid`.
- Với tìm lai ở 100k, phần tìm chữ (BM25, chạy trên CPU) chiếm 21 trong 26 ms (`results/ai_ops.md`): gộp phần vector không cứu được nhiều; muốn nhanh hơn phải tăng tốc phần tìm chữ.

### Đối đầu ba thao tác AI (2026-12-15)

Nguồn: `results/compare_ai_ops.md`, `results/compare_ai_ops.json`, mã `H:\synGraph-compare\compare\ai_ops.py`.
- Chấm nhiều vector trên card hơn Qdrant/Milvus CPU (20 ms chính xác, so với 23 ms HNSW đúng 93% và 257 ms quét chính xác, 100k).
- **Kết quả âm:** tìm lai 100k thua Milvus HNSW ~8 lần (24,7 so 2,9 ms) do BM25 Python; chia nhóm 1M thua Neo4j GDS ~3,6 lần (36,6 so 10,2 s); chấm nhiều vector trên CPU thua Qdrant 3–5 lần.
- **Bài học đo:** nhiều văn bản có điểm BM25 bằng nhau, đáp án chuẩn phải phá hòa cố định ở ranh giới cắt; Qdrant đánh hạng RRF từ 0 nên đặt k=61 để khớp công thức k=60.

### Tăng tốc tìm lai và chia nhóm, giữ kết quả từng bit (2026-12-15)

Nguồn: `results/compare_ai_ops.md`, `results/ai_ops.md`, mã `syngraph/textindex.py`, `syngraph/store.py`, `syngraph/community.py`; kiểm thử `tests/test_hybrid.py`, `tests/test_community.py` (375 kiểm thử đạt, 3 bỏ qua). Máy: i5-13600K, RTX 4070 (driver 610.88), Windows 11, hạt giống 7.

**Cách tìm chỗ chậm:** cProfile. Tìm lai: sắp xếp trong BM25 (`np.unique`) chiếm khoảng 7/12 ms của phần từ khóa. Chia nhóm 1M: modularity trên máy chủ khoảng 10 s, sắp xếp khi gộp cạnh khoảng 5 s, tách thành phần liên thông 2,7 s.

**Nguyên lý:** (1) BM25 cộng dồn vào mảng theo số hàng; mọi đóng góp đều dương nên lọc khác 0 là đủ, thứ tự cộng không đổi. (2) Văn bản và vector là hai việc độc lập nên chạy gối nhau (NumPy nhả khóa GIL). (3) Gộp cạnh: đóng (khóa, trọng số) vào một số 63 bit rồi sắp giá trị. (4) Phần cộng số nguyên và lan nhãn đưa sang card; tổng cộng dồn bằng số nguyên nên không phụ thuộc thứ tự.

**Đo trước/sau trong cùng tiến trình, đã tắt EcoQoS** (số giữa): tìm lai 100k card 8,18 → 3,03 ms, CPU 8,99 → 5,00 ms (5 vòng × 100 câu); chia nhóm card 100k 2,6 → 1,8 s, 1M 25 → 9,7 s (3 vòng xen kẽ). Kết quả cũ và mới bằng nhau ở mọi vòng; BM25 so từng byte trên 300 câu, 679.884 kết quả, có sửa/xóa và lọc.

**Kết quả âm và cảnh báo đo:**
- Luồng phụ không lợi rõ ở 10.000 văn bản, nên chỉ bật từ 20.000.
- Số "thua ~8 lần" ở lượt đối đầu đầu tiên bị phóng đại do điều kiện đo (EcoQoS, card ở xung nghỉ): mã cũ đo lại chỉ 8 ms chứ không phải 24,7 ms. Luôn đo trước/sau trong cùng điều kiện.
- Máy dùng chung làm độ trễ một câu trên card lệch tới hơn 2 lần (chỉ nghĩa 100k: 3,7–10 ms).
- p95 tìm lai trên card (9–23 ms) còn cao hơn Milvus/Qdrant (4–9 ms).
- Chia nhóm 1M chỉ ngang tới nhỉnh hơn Neo4j GDS (1,03–1,23 lần); phần chờ card khoảng 3 s là chỗ còn lại lớn nhất (cần giữ cả vòng lặp trên card).


### Bốn cải tiến tiếp theo: gom nhiều người, vector nén int8, chia nhóm cả vòng trên card, đo câu chậm (2026-12-15)

Máy chung cho cả phần: i5-13600K (20 luồng), RTX 4070 12 GB (driver 610.88), Windows 11 10.0.26300, Python 3.14.5, NumPy 2.5.5. Máy dùng chung với phiên khác, nên mỗi bảng ghi kèm tải máy lúc đo. Mọi tối ưu ở đây đều giữ kết quả giống từng bit, nên đều nằm ở đường mặc định.

**1. Gom nhiều câu hỏi một lượt.**
- Nguồn: `results/ai_ops.md` (mục "Nhiều người hỏi cùng lúc"), `results/ai_ops.json`.
- Mã: `syngraph/store.py` (`hybrid_search_many`, `search_parts_many`), `syngraph/textindex.py`, `server/app.py` (`_answer_many`).
- Chạy lại: `python bench/ai_ops_bench.py batch`.
- Kết quả: 64 câu tìm lai trên card nhanh hơn 6,5 lần ở 10k (91 → 14 ms) và 2,4 lần ở 100k (216 → 89 ms). Trên CPU chỉ 1,4–1,5 lần.
- **Kết quả âm:** lần đầu chỉ được 808 → 716 ms. Đo từng phần thấy 1,16/1,39 s nằm ở `np.unique` khi gộp danh sách bản ghi của các từ. Đã thay bằng `np.flatnonzero` trên mảng điểm. Cách này đúng vì mọi đóng góp BM25 đều dương.

**2. Vector không vừa card: bản nén int8 kèm chặn trên chắc chắn.**
- Nguồn: `results/card_codes.md`, `results/card_codes.json`.
- Mã: `syngraph/card_codes.py`; kiểm thử `tests/test_card_codes.py`.
- Chạy lại: `python bench/card_codes_bench.py --rows 1000000 --dim 384`. Dữ liệu là 2.000 tâm, độ tán 0,35, seed 7; câu hỏi seed 8.
- **Nguyên lý:** chặn trên = `điểm_int8·scale + |q|·slack + 1e-30`, với slack = (|v−v̂| + 6γ(|v|+|v̂|))·1,001 và γ = d·u/(1−d·u).
  - Chặn này bao cả sai số làm tròn float32 của chính card.
  - Chọn M bản có chặn trên cao nhất, tính lại chính xác. Dừng khi chặn trên thứ M nhỏ hẳn điểm thật thứ k, nếu không thì nhân đôi M.
  - Kết quả giống từng bit, nên bật mặc định. Không cần công tắc "chấp nhận sai lệch".
- **Số liệu, 1M × 384:**

  | Số câu cùng lúc | Chép từng khối | Bản nén | float32 nằm sẵn trên card |
  |---:|---:|---:|---:|
  | 1 | 262 ms | 8,0 ms | 4,3 ms |
  | 64 | 808 ms | 101 ms | 36,9 ms |

  Mỗi câu chỉ tính lại 54–70 bản ghi. Không câu nào phải quay về cách cũ.
- **Điều học được:**
  - Chặn trên lỏng dần theo số chiều với dữ liệu không cụm (sai lệch 0,33 ở 768 chiều).
  - Chỗ nghẽn mới là bộ chọn top-k trên card. Bộ chọn dùng sắp xếp chèn nên chi phí tăng nhanh theo k: k=256 tốn khoảng 40–73 ms ở 200k × 128.

**3. Chia nhóm: cả vòng Louvain trên card.**
- Nguồn: `results/ai_ops.md`, `results/compare_ai_ops.md`.
- Mã: `syngraph/community.py`; kiểm thử `tests/test_community.py`.
- **Cách làm:** ba kernel, mỗi cạnh một luồng: WIDE, RATE, CHOOSE. Trạng thái mỗi nút là một mảng 3n trên card. Mỗi vòng, máy chủ chỉ đọc về số nút vừa đổi nhóm. Cộng bằng số nguyên theo thứ tự cố định, nên nhãn giống hệt bản CPU.
- **Số liệu:** 1M nút (8,6M cạnh) mất 5,3 s, so với CPU 76 s và bản trước 9,9–11,5 s. 100k nút mất 0,43 s. Tải máy 43%.
- **So với đối thủ:** igraph Leiden 14,1 s, Louvain 24,5 s, đo cùng buổi. Neo4j GDS 9,0–14,3 s (lượt 1, chưa đo lại).
- **Kết quả âm:** kernel mỗi nút một luồng (MOVE) chậm hơn hẳn. Ở các tầng sau, mỗi luồng phải làm O(bậc²) việc trong khi phần lớn card ngồi không.

**4. Đo câu chậm khi nhiều người cùng lúc.**
- Nguồn: `results/tail_latency.md`, `results/tail_{cuda,cpu}{,_after}.json`, `results/tail_open_cuda.json`.
- Mã đo: `bench/concurrency_bench.py`.
- **Phương pháp:**
  - Máy chủ gửi `Server-Timing` (xếp hàng, tính, tổng trong máy chủ, cỡ nhóm). Bộ đo tách 1% câu chậm nhất thành bốn phần: xếp hàng, tính, phần còn lại trong máy chủ, và ngoài máy chủ.
  - Văn bản rút theo luật Zipf (mũ 1,3, kho 50.000 từ, 30 từ mỗi văn bản, câu hỏi 4 từ).
  - Có thêm kiểu vòng mở (`--rate`, đến theo Poisson, độ trễ tính từ lúc lẽ ra phải gửi) để tránh lỗi coordinated omission.
  - 20k × 384, seed 0, 5 s mỗi mức.
- **Phát hiện:** lệnh ghi bị "bỏ đói" khi đọc là tìm lai. Với 64 người, ghi p50 là 0,75 s (card) và 0,98 s (CPU).
  - Đo trong cùng tiến trình thì một lần ghi chỉ tốn 2–5 ms, nên đây là lỗi hàng đợi chứ không phải việc ghi nặng.
  - Nguyên nhân: mỗi câu tìm thêm một việc vào hàng FIFO của luồng kho, và mỗi lượt ghi 50 ms phải xếp sau tất cả.
- **Sửa:** mỗi đợt tìm chỉ chiếm một chỗ; phần vượt 256 câu xếp xuống cuối hàng. Kết quả sau khi sửa:
  - Ghi p50 còn 132 ms (card) và 221 ms (CPU).
  - Số yêu cầu/giây tăng 812 → 1235 (card) và 574 → 736 (CPU).
  - Đổi lại, đọc p50 ở 64 người tăng 12 → 36 ms, vì những người trước đây bị kẹt ở lệnh ghi nay quay lại đọc.
- **Kết quả âm / không tái hiện:** một lần thấy 1% câu tìm lai lẻ trên card chậm 15,5 ms trong khi số giữa là 2 ms.
  - Không phải do lần chạy đầu, cũng không phải do Python dọn bộ nhớ (chỉ 1 lần dọn thế hệ 2 trong một lần đo; `gc.freeze` không đổi gì).
  - Đo lại chỉ còn 4,6 ms. Nhiều khả năng do tiến trình khác dùng card (lúc đó card bận 68%).
- **Cảnh báo đo:**
  - Mỗi ô chỉ đo một lần. Việc không đổi gì (`mixed`) vẫn lệch tới 15% giữa hai lần.
  - Với 64 người trên CPU, một nửa thời gian của câu chậm nằm "ngoài máy chủ": bên gọi và máy chủ tranh nhau chạy trên cùng máy. Đây là giới hạn của cách đo, không phải chi phí thật.
- **Vòng mở** (card, `hybrid_mixed`, 64 người; nguồn `results/tail_open_cuda.json`, mục "Phát hiện 5" trong `results/tail_latency.md`):
  - Lần đo đầu sai: ở 600 câu/giây, đọc p99 là 0,9 s và gần hết nằm "ngoài máy chủ". Có ba nguyên nhân:
    - card bị phiên khác dùng (52%);
    - bộ đo chưa tách phần "gửi trễ" (mỗi người gửi lần lượt trên một kết nối, nên câu sau chờ câu chậm trước);
    - lệnh ghi chưa báo `Server-Timing`.
    Cả ba đã sửa hoặc được ghi lại. Bài học: luôn xem card có bận không trước khi đo.
  - Đo lại khi card rảnh, đọc p50 / p99 (ms):

    | Mức đến (câu/giây) | Đọc p50 / p99 (ms) |
    |---:|---|
    | 600 | 6,2 / 74 |
    | 1000 | 10,7 / 114 |
    | 1150 | 18,4 / 272 |

  - Trong máy chủ, câu đọc chỉ tốn 20–40 ms. Phần còn lại của đuôi chậm là gửi trễ sau lệnh ghi của chính người đó.
  - Ép đĩa thường 2,2 ms (p99 4,3 ms), nhưng hiếm khi có lần lên tới 300 ms.

## PageRank giữ vòng trên card, nhiều xung, lớp năng lượng (2026-12-15)
Nguồn: `results/pulse_energy.md`, `results/pulse_energy.json`, `bench/pulse_bench.py`, `syngraph/graph.py`, `syngraph/energy.py`, `tests/test_pagerank_many.py`, `tests/test_energy.py`.
- **Phương pháp:** RTX 4070, driver 610.88, Python 3.14.5, NumPy 2.5.4; card rảnh (0%); hạt giống 7; trung vị 5 lần sau 1 lần làm ấm; đồ thị 16 cạnh/nút cộng một hub nhân tạo (bậc vào 20.012 ở 1M).
- **Bài học đo:** chi phí PageRank 1M không nằm ở kernel (~32 ms/20 vòng) mà ở tính sẵn trên CPU (250–300 ms) và sắp xếp top-k 1M dòng (100–200 ms). Tối ưu kernel trước khi profile toàn đường gọi sẽ không thấy lợi. Sửa: nhớ kết quả tính sẵn trong chỉ mục + `partition`.
- **Nhiều xung:** đọc bảng cạnh một lần cho nhiều cột: mỗi xung rẻ hơn 5,5× (100k) và 2,4× (1M). Đáng kể nhất khi đồ thị vừa trong bộ đệm card.
- **Số nguyên cố định làm cho "đẩy" (nguyên tử) giống "kéo" từng bit** vì phép cộng số nguyên giao hoán; với số thực không có tính chất này nên PageRank float phải giữ thứ tự cố định hoặc chấp nhận lệch bit cuối (chọn: cộng theo khối cố định, card == CPU-SynBit từng bit, lệch < 2e-5 với NumPy).
- **Kết quả âm/giới hạn:** (1) ngưỡng chọn kéo/đẩy "đẩy khi < 1/8 nút hoạt động" sai: đẩy thắng ở mọi mức dày (1M: 8,5 vs 16,4 ms ở 100% hoạt động) nên bỏ; (2) sàn lượng tử hóa 1/4096 làm tín hiệu biến mất sau vài chục bước; (3) chia cạnh hub chỉ nhanh hơn 17% ở 1M và đổi thứ tự cộng nên là tùy chọn; (4) "kéo thưa" 1M chậm 25 ms bất thường chưa giải thích được; (5) chưa kiểm chứng lớp năng lượng làm kết quả tốt hơn.
- **Không so sánh thẳng với bản cũ** (716 ms ở 1M, không hub): mã cũ bị ghi đè, đồ thị đo mới có hub.

## Trọng số học được và xếp hạng lại (2026-12-15)
Nguồn: `results/learned_weights.md`, `results/rerank.md`, `results/rerank.json`, `bench/rerank_bench.py`, `syngraph/learning.py`, `syngraph/hybrid.py`, `tests/test_learning.py`, `tests/test_hybrid.py`.
- **Nguyên tắc thiết kế (học có kiểm soát):** hệ số nhân phủ lên trọng số khai báo (không ghi đè); trần/sàn chặn tự củng cố vô hạn; chỉ đổi khi có bằng chứng từ ngoài; suy giảm do người gọi chủ động (không theo đồng hồ) để nhật ký chạy lại ra đúng kết quả; phiên bản + quay lui. Tốc độ học được ghi vào từng dòng nhật ký để việc phát lại không phụ thuộc giá trị mặc định về sau.
- **Chưa có số liệu về chất lượng:** chưa chứng minh lớp này làm câu trả lời tốt hơn (phép thử chấp nhận của P3 cần nhật ký câu hỏi thật). Không nên nêu nó như một kết quả.
- **Xếp hạng lại:** RTX 4070 rảnh, Python 3.14.5, NumPy 2.5.4, hạt giống 7, trung vị 5–7 lần. Ở 50–100 ứng viên, `fuse` + `diversify` dưới 0,1 ms/câu (<4% lô 64 câu, 100k bản ghi); ở 1000 ứng viên `fuse` cũ 0,6 ms/câu (~17% lô).
- **Tối ưu giữ nguyên bit:** `fuse` bằng NumPy (cộng điểm theo đúng thứ tự các bảng) nhanh gấp 1,9 lần ở 1000–5000 ứng viên, giống từng bit với bản cộng từng dòng; chậm hơn 0,008 ms/câu ở 50 ứng viên (kết quả âm nhỏ, giữ một đường mã).
- **Bài học:** đo trước khi tối ưu: xếp hạng lại tưởng là điểm yếu (chạy Python trên CPU) nhưng thực tế không đáng kể ở cỡ ứng viên mặc định.

## Cập nhật gần đúng, lưu chỉ mục, sao chép đồng bộ, nhiều kết nối (2026-12-15)
Nguồn: `results/incremental.md`, `results/index_reopen.md`, `results/sync_replication.md`, `results/concurrency_many.md` (+ `.json`), `results/selective.md`; mã đo `bench/incremental_bench.py`, `bench/index_reopen_bench.py`, `bench/sync_write_bench.py`, `bench/concurrency_bench.py`, `bench/selective_bench.py`.
- **Phương pháp chung:** Windows 11, i5-13600K, Python 3.14.5, NumPy 2.5; dữ liệu giả lập hạt giống cố định; máy dùng chung với phiên khác nên chỉ tin bậc độ lớn. Mặc định luôn quét hết và chính xác; mọi chế độ gần đúng là tùy chọn lúc chạy hoặc cài đặt chỉ mục ghi trong bản chụp/nhật ký để chạy lại ra cùng kết quả.
- **Cập nhật gần đúng (`update_probes`):** thêm một bản ghi nhanh 3–9× nhưng mất 8–30% cạnh đúng; sửa chỉ nhanh 1,2–2× vì phần gỡ cạnh cũ không đi qua chỉ mục. Độ đúng tụt khi kho lớn lên (probes 8: 92% ở 50k → 82% ở 200k) với dữ liệu giả lập không có cụm thật. **Kết quả giới hạn**, chưa có số ở 1 triệu.
- **Lưu chỉ mục:** mở lại kho không dựng lại chỉ mục (tiết kiệm 2,5–13 s mỗi trường ở 100k–400k × 128); chỉ mục lưu hỏng bị từ chối, không bỏ qua.
- **Sao chép bán đồng bộ:** chờ 1 xác nhận thêm ~3,7 ms/lần ghi trên loopback (3,1 → 4,8 → 8,5 ms trung vị); chưa đo qua mạng thật.
- **Nhiều kết nối:** thông lượng phẳng từ 64 đến 1.024 kết nối (expand ~2,3k/s, search ~0,8k/s) vì một luồng xử lý; độ trễ tăng tuyến tính theo số kết nối. Nghi vấn "search tụt ở 64" **bác bỏ** (là nhiễu do máy bận). Lỗi duy nhất: `ConnectionRefusedError` lúc 1.024 kết nối mở cùng lúc (3–40 trên ~5.500 yêu cầu).
- **Âm tính / thử rồi bỏ:** gom hàng ứng viên theo khối nhỏ để bớt chi phí sao chép (thấy 2× nhưng nhiễu lớn và kết quả không còn giống từng bit ở khối ≥ 2048) nên không đưa vào; xem thêm tìm chọn lọc trong `results/selective.md`.

## So với Neo4j và Milvus ở 1 triệu vector thật, cùng qua mạng (2026-12-15/16)
Nguồn: `results/compare_1m.md`; số gốc `H:\synGraph-compare\results\big_1000000\*.json`; mã `compare/big_data.py`, `big.py`, `big_systems.py`, `big_report.py`, `big_why.py`.
- **Phương pháp:** Cohere 1M × 768, hạt giống 7, 300 câu lần lượt rồi 1/16/64 người × 8 giây từ 8 tiến trình, khởi động 4 giây, mỗi lúc một hệ. Cùng 15.279.516 cạnh cho cả ba. Đáp án từ bộ đề công bố, NumPy, `oracle.py`, BFS riêng. i5-13600K, RTX 4070 (610.88), Windows 11; Milvus 2.6.22, Neo4j 2026.11 trong Docker giới hạn 7 GB.
- **Kết quả dương:** đi 2 bước p50 0,35 ms so với 3,0 (Milvus) và 3,4 (Neo4j), giống hệt đáp án 100%. Tìm quét hết 9,45 ms, ngang Milvus quét hết trên card (9,59).
- **Kết quả âm:** 64 người tìm: 801/s so với CAGRA 3.059/s ở recall 0,994. Lọc ~1%: 11,7 ms so với 4,0. Đường ngắn nhất: 7,6 so với 0,84 ms, 146 so với 11.518/s. Đi 2 bước từ 16 người: 3.505 so với 5.138/s của Neo4j. Ghi chậm hơn 1,7–12 lần (nhưng chỉ synGraph tính lại cạnh).
- **Nguyên nhân (`why_syngraph.json`):** mặt nạ lọc tính lại mỗi câu 2,0 ms; gom 9.887 dòng rải rác từ RAM rồi chấm 10,9 ms; BFS trên card quét mọi nút mỗi bước 7,4 ms trong khi đường NumPy 1,65 ms; máy chủ một luồng giữ thông lượng phẳng ~3,5k/s.
- **Bài học về đo:** (a) cùng tiến trình làm lợi thế bị phóng đại: ở 100k synGraph "thắng" cả tìm và ghi, qua mạng ở 1M thì không; (b) phải đo cả một người lẫn nhiều người, vì thứ hạng đi 2 bước đảo ngược; (c) `selective` nhanh hơn trên CPU khi một người hỏi nhưng không gộp được nên trên card đông người chậm hơn mặc định 8 lần; (d) máy chủ đóng kết nối rảnh quá 30 giây, bộ đo phải tự nối lại; (e) trên Windows `python` trong venv là trình gọi trung gian, đo RAM phải cộng tiến trình con (4 MB so với 4.554 MB thật).

## Sửa tìm có lọc và đường ngắn nhất ở 1 triệu (2026-12-16)
Nguồn: `results/compare_1m.md`; số gốc `H:\synGraph-compare\results\big_1000000\gather.json`, `path.json`, `why_syngraph_before.json`, `syngraph_cuda.json` (cũ: `before_fix/`); mã `syngraph/compute.py` (`_gather_source`, `_search_rows`), `syngraph/store.py` (`_where_mask`, `shortest_path`), `syngraph/graph.py` (`bfs_levels`, `bfs_kernel`), `tests/test_card_gather.py`, `tests/test_graph.py`, `tests/test_attributes.py`; bộ đo `compare/big_gather.py`, `big_path.py`, `big_why.py`.
- **Phương pháp:** cùng máy và bộ dữ liệu như phần so Neo4j/Milvus (i5-13600K, RTX 4070, driver 610.88, Cohere 1M × 768, hạt giống 7); đo trong tiến trình rồi chạy lại trọn bộ qua máy chủ (`sh compare/big_all.sh 1000000 syngraph_cuda`). Chạy kiểm thử thẻ cần `SYNBIT_PATH`; không có biến này các kiểm thử card bị bỏ qua nên "xanh" không chứng minh gì.
- **Nguyên tắc giữ kết quả giống hệt:** nhân gom-rồi-chấm cộng `s += b*a` theo đúng thứ tự chiều như nhân quét hết, nên điểm giống từng bit với mọi kích thước lô (`test_card_gather.py` so bit với quét hết, gồm điểm bằng nhau, ngưỡng, giới hạn). Khoảng cách BFS là duy nhất nên đổi đường tính giữa chừng không đổi kết quả.
- **Kết quả (1M, p50 ms):** lọc còn 1%: trong tiến trình 11,03 → 1,49; qua mạng 11,7 → 2,43 (Milvus quét hết 4,0; HNSW 4,7–5,1; Neo4j 6,9–8,5); lượt/giây 1/16/64 người: 90/506/752 → 404/1.588/1.665. Danh sách khớp nhớ lại: 2,04 → 0,001. Đường ngắn nhất: trong tiến trình 7,9 → 1,47; qua mạng 7,61 → 1,71; 129/141/146 → 457/528/522 lượt/giây (Neo4j 0,84 ms; 808/9.852/11.518).
- **Điểm hòa vốn gom so với quét hết (`gather.json`, ms, 1 câu / 16 câu; quét hết ≈ 8,0 / 14,4):** 1/1024 0,49/0,76; 1/256 0,75/1,03; 1/100 1,40/1,55; 1/64 1,80/2,08; 1/32 2,78/4,57; 1/16 3,95/7,91; 1/8 5,04/12,18; 1/4 7,19/19,47. Với 16 câu, gom thua quét hết từ khoảng 1/8; với 1 câu hòa vốn khoảng 1/4 → ngưỡng `GATHER_SHARE = 8`.
- **Kết quả âm:** (1) nhân "một luồng cho mỗi cặp (dòng, câu)" tệ khi có nhiều câu (16 câu ở 1/100: 10,6 ms, vì mỗi luồng đọc lại cả vector dòng); phải chia theo câu (mỗi luồng giữ vài câu) mới ra 1,55 ms. (2) `selective` gom bằng CPU (10,9 ms) nay chậm hơn mặc định trên card; giữ làm tùy chọn cho CPU. (3) BFS thuần card không thắng: ~9 ms mỗi bước ở độ sâu xa; chỉ CPU: 36–243 ms (khoảng 28 ns/cạnh mở); kết hợp 13–30 ms trên 12 cặp xa (`path.json`).
- **Ngưỡng chuyển CPU → card:** `HAND_OFF_SHARE = 16` (chuyển khi một bước sắp mở hơn n/16 cạnh); phẳng/gần tốt nhất trong 4…128. Chỉ đo một máy, một bộ dữ liệu.
- **Giới hạn:** gom chỉ dùng khi xin ≤ `top_limit` (256) kết quả và vector nằm hết trên card; trong lượt đo này máy chủ còn nghẽn khi đọc đồ thị bằng một tiến trình. Xem [lượt chia tải ngày 2026-12-17](#đọc-đồ-thị-trên-một-cổng-khi-nhiều-người-hỏi-2026-12-17). Một kiểm thử chuyển nhóm (`test_failover`) từng lỗi một lần do mạng, chạy lại 2 lần đều xanh; không liên quan thay đổi này.

## Chỉ mục gần đúng trên card, kernel tính điểm xếp ô 16×4, đường ngắn nhất hai đầu, trần của máy chủ (2026-12-16)
Nguồn: `results/compare_1m.md`; số gốc `H:\synGraph-compare\results\big_1000000\ann_auto.json`, `tiles.json`, `threads.json`, `floor_cpu.json`, `syngraph_cuda_before_tiles_and_path.json` (trước), `syngraph_cuda.json` (sau); mã `syngraph/compute.py` (`_TILE`, `score_rows`, `_score_source`), `syngraph/store.py` (`_score_rows`, `shortest_path`), `syngraph/graph.py` (`marks`), `tests/test_card_gather.py`, `tests/test_bidirectional_path.py`; bộ đo `compare/big_ann.py`, `big_threads.py`, `big_floor.py`.
- **Phương pháp:** cùng máy/bộ dữ liệu như các phần trên (i5-13600K, RTX 4070 12 GB driver 610.88, Windows 11, Python 3.14.5, Cohere 1M × 768, hạt giống 7). Đo trong tiến trình (200 câu, recall@10 so với đáp án công bố) rồi chạy lại trọn bộ qua máy chủ. Trước mỗi lần đo kiểm card rảnh (`nvidia-smi`: ~3%, 3,5 GB).
- **Kết quả dương (giữ kết quả giống từng bit):** nhân tính điểm đổi từ ô 8 câu × 8 vector sang `width=16` câu × 4 vector. Quét hết một lô 64 câu: 59,9 → 34,3 ms (1.068 → 1.869 câu/s); lô 16: 15,8 → 9,5; lô 128: 118,9 → 68,8. Một câu lẻ không đổi (8,9 ms: bị băng thông bộ nhớ chặn). Thứ tự cộng theo chiều không đổi nên điểm giống từng bit với mọi cỡ lô (`test_scores_do_not_depend_on_batch_size`: lô 1/2/15/16/17/21).
- **Vì sao:** mỗi nhóm `width` câu đọc lại cả ma trận 3 GB, nên thời gian lô ∝ số nhóm cho tới khi thành tính toán chặn. Quét ô (ms, 64 câu; rộng×cao): 8×8 59,3; 4×8 111,9; 8×4 61,9; **16×4 34,0**; 16×8 34,9; 32×2 35,6; 32×4 34,4; 32×1 57,6; 64×1 76,3; 64×2 44,9; 16×2 38,3; 16×1 52,9; 2×8 219; 1×8 427. Chiều cao hầu như không ảnh hưởng; chiều rộng tăng thông lượng tới 16 rồi phẳng (~1.860 câu/s, còn khoảng 18% đỉnh ALU, phần còn lại thuộc trình biên dịch).
- **Kết quả âm (1):** kéo `p{a} = (q0 + a) * dim` ra ngoài vòng lặp trong `_score_source`: không nhanh hơn, đã bỏ.
- **Kết quả âm (2) — tìm gần đúng (IVF) trên card:** phép chấm riêng các dòng ứng viên (`score_rows`) nay chạy trên card, điểm giống từng bit quét hết (`test_approximate_search_scores_on_card`). 1M × 768, `Ivf(lists=1000)`, dựng 16,2 s. Recall@10 / ms (card so với CPU cũ): probes 8 → 0,8205: 1,78 so với 13,7; 16 → 0,8925: 2,79 / 26,3; 32 → 0,955: 4,0 / 55,5; 48 → 0,973: 5,18 / 67,8; 64 → 0,982: 6,46 / 88,7; 96 → 0,9915: 8,68 / 133,6. Card nhanh hơn đường CPU cũ 8–15 lần, nhưng **đạt 99% cần 96 probes (9,6% số dòng) = 8,7 ms ≈ quét hết (8–9,5 ms)**, tức không có lợi độ trễ ở mức 99%. Lý do: gom mỗi dòng trên bố cục chuyển vị `[chiều, số dòng]` tốn ~0,09 ms/1k dòng (đọc rải) so với 0,008 ms/1k dòng khi quét; ở probes 32: nhân 2,46 ms, `np.sort` các dòng ứng viên 1,36 ms, tìm ứng viên 0,4 ms. Mỗi câu tự quét nên không dùng chung được lần đọc bộ nhớ như lô quét hết (~650 câu/s ước tính, thấp hơn 1.869). Hướng này đã làm tiếp cùng ngày: xem mục "Chỉ mục cụm xếp liền, ghi chia nhau một lần quét" ngay dưới.
- **Kết quả âm (3) — trần của máy chủ:** HTTP trần (xử lý rỗng) ≈ 0,080 ms/yêu cầu trong tiến trình; `/health` thật 0,105 ms (đi qua luồng kho: +0,023 ms). Trần ~4–6 nghìn yêu cầu rỗng/s; đi 2 bước 2,9–3,6 k/s, đường ngắn nhất 2,0–2,4 k/s. Nhiều luồng trong tiến trình: phép đi không tăng (GIL), đường NumPy tăng ~2,2 lần ở 8 luồng. `sys.setswitchinterval` 0,005/0,0005/0,00005: nhiễu, mức nhỏ làm trần rỗng tệ hơn, đường ngắn nhất 1,96k → 2,3–2,4k ở 64 người (trong dao động) → không dùng. Song song thật cần nhiều tiến trình bản sao đọc (đã có sao chép) hoặc Python không GIL; chưa làm vì rủi ro nhất quán và trái với hướng một máy chủ biên.
- **Đường ngắn nhất hai đầu:** tìm theo chiều rộng từ hai phía, mỗi lần mở phía có biên nhỏ hơn; dừng khi hai biên chạm nhau ở tầng đã đủ. Khoảng cách là duy nhất nên kết quả giống một phía; vượt ngân sách thì quay về một phía kết hợp (`test_bidirectional_path.py`). Bảng đánh dấu mỗi luồng riêng (`g.marks()`), dấu `graph_index()` dùng `np.count_nonzero(alive)` thay vì quét lại: 0,48 → 0,026 ms. Trong tiến trình 1,47 → 0,32 ms.
- **Lỗi đo đã gặp:** chạy bộ đo bằng venv của synGraph thiếu `psutil` (dùng venv của `synGraph-compare`); đường `/tmp/...` không thấy được từ Python Windows; `os._exit` làm mất đầu ra qua ống nếu không `flush`.
- **Ghi lẻ ở 1M (`H:\synGraph-compare\results\big_1000000\writes_why.json`, mã `compare/big_writes.py`):** trong tiến trình, trên bản sao kho, trung vị 30 lần. Cả lần ghi bền: sửa 24,6 / thêm 10,2 / xóa 11,4 ms; cùng việc không qua nhật ký: 24,1 / 9,7 / 10,7 ms; nhật ký + ép đĩa một bản ghi 0,3 ms. cProfile (20 lần sửa): `_unlink`→`fill_rows`→`search` 16 ms mỗi lần, `_relate`→`_scan` 10 ms; thời gian nằm ở đồng bộ card (`cuda.sync` 0,43 s trên 0,58 s). Vậy sàn của một lần ghi chính xác là mỗi lượt một lần quét 3 GB (~9 ms). Theo lô `upsert_many` chia nhau lần quét: 1 / 4 / 16 / 64 bản ghi → 23 (lần đầu, khởi động) / 6,5 / 2,3 / 1,5 ms mỗi bản ghi. Trước sửa, máy chủ gom ghi đồng thời bằng `upsert_group` nhưng mỗi bản ghi vẫn gọi `store.upsert` riêng (chỉ chia lần ép đĩa); đã sửa cùng ngày, xem mục ngay dưới. Cách làm kết quả đổi (`Ivf(update_probes=N)`) đã có, chỉ bật tùy chọn (`results/incremental.md`).

## Chỉ mục cụm xếp liền, ghi chia nhau một lần quét, quyết định không viết lại máy chủ (2026-12-16)

- **Máy/phiên bản:** i5-13600K, RTX 4070 12 GB (driver 610.88; khoảng 3,6 GB card do tiến trình khác dùng), Windows 11, Python 3.14, SynBit CUDA. 1M × 768 vector Cohere, `Ivf(lists=1000)` dựng 16,2 s. Các lệnh chạy trong `H:\synGraph-compare`: `python -m compare.big_ann`, `compare.exp_contig`, `compare.big_group`, `compare.exp_batch_eq4`, `compare.http_profile`, `compare.http_loop_floor`. Kiểm thử: `tests/test_card_gather.py`, `tests/test_group_card.py`, `tests/test_grouping.py`.
- **Nguyên lý (1) — đọc liền thay vì nhặt rải:** ma trận trên card là `[chiều, số dòng]` nên nhặt dòng rải rác đọc kém. Bản sao thứ hai có thứ tự cột theo cụm (`SearchIndex.layout()`), mỗi truy vấn đọc một khúc liền cho mỗi cụm (`Hits.score_clusters`, `GpuCompute._ordered_copy`). Cùng thứ tự cộng cố định nên điểm **giống từng bit** cách nhặt rải (kiểm bằng `==`). Bản sao chỉ dựng khi ≤ 60% bộ nhớ card còn trống (≈ 3,07 GB ở 1M × 768), dựng lười ở lần hỏi gần đúng đầu (1–2 s); dòng thêm/sửa sau khi dựng chỉ mục luôn chấm từ bản chính rồi gộp.
- **Số đo (1):** recall@10 và p50 ms (xếp liền / nhặt rải cũ trên card / CPU): probes 8 → 0,8205: 0,75 / 1,94 / 12,8; 16 → 0,8925: 1,49 / 2,57 / 24,6; 32 → 0,955: 2,65 / 4,33 / 48,4; 48 → 0,973: 2,26 / 4,76 / 72,4; 64 → 0,982: 2,70 / 5,96 / 93,9; 96 → 0,9915: **4,26** / 8,77 / 137,5. Độ đúng giống nhau ở cả ba. Quét hết 8–9,5 ms nên nay mức 99% gần gấp đôi quét hết (kết quả âm của mục trước đã được đảo). Nguồn: `H:\synGraph-compare\results\big_1000000\ann_auto.json`. Lưu ý: ngưỡng điểm của bộ đo là 1e-6 nên mọi dòng đều qua (xấu nhất); ngưỡng thật lọc bớt trước khi sắp.
- **Kết quả âm/bài học (nhân):** microbench 96 nghìn dòng, 1 câu: nhặt rải 4,06 ms; đọc liền 1,03 (1 dòng/luồng), 0,94 (2), 0,89 (4), 0,89 (8). Cho mỗi luồng nhiều dòng làm nhặt rải chậm hơn (5,7 ms ở 4 dòng/luồng) nên nhân 4 dòng/luồng chỉ dùng cho đọc liền. Nguồn: `ann_order.json`.
- **Nguyên lý (2) — ghi đồng thời chia nhau một lần quét:** trên card tổng được cộng theo thứ tự cố định nên điểm của một dòng không phụ thuộc cỡ lô (`batch_bit_exact`), nên nhóm ≤ 16 bản ghi dùng chung một lần quét mà id và điểm giống từng bit ghi lần lượt (36 ca: 0 sai). **Trên CPU không đúng** (phép nhân ma trận làm tròn khác theo cỡ lô; kiểm thử `test_group_is_bit_identical_to_single_writes_with_one_sync` hỏng khi áp lô vô điều kiện) nên chỉ bật khi `shares_scan()` (card, không `update_probes`). Cờ `cut` (gợi ý bảo thủ) có thể khác: 3 so với 4 cờ thừa trong 36 ca; lô ít hơn. Số đo ở 1M (ms mỗi bản ghi, từng cái / chia nhau): 4 → 50,9 / 10,5; 16 → 23,0 / 6,0; 64 → 19,6 / 6,6; một bản ghi 12,7. Nguồn: `group_writes.json`.
- **Kết quả âm (3) — không viết lại máy chủ HTTP:** đo từng đoạn một yêu cầu (chỉ 1 người, vì Python 3.12+ chỉ cho một cProfile; chạy 16 người treo): phần lớn nằm ở thư viện HTTP chuẩn (`ThreadingHTTPServer`), sàn 4,4–7 nghìn `/health`/s, đi liên kết ≈ 2,1 nghìn/s. Ước tính vòng lặp bất đồng bộ + luồng: +25% (không thay đổi thứ hạng so với Neo4j); gộp ghi đầu trang và thân: ≈ 5%. Rust hoặc nhiều tiến trình: việc lớn, card gắn một tiến trình, Windows không có fork. Chưa làm cho tới khi có tải đọc đông thật. Nguồn: `compare/http_profile.py`, `http_loop_floor.py`, `big_floor.py`, `big_threads.py`.
- **Nguyên lý (4) — chọn top-k trên card cho tìm gần đúng, có kiểm chính xác:** điểm các dòng ứng viên nằm sẵn trên card (`_gathered(keep=True)`); `CardTop.select` chọn top `k = min(giới hạn trên, limit + max(limit, 16))` với mặt nạ `allowed` rồi chỉ tải k dòng. Hòa điểm ở card theo vị trí chứ không theo mã bản ghi, nên chấp nhận kết quả chỉ khi card trả < k dòng (đã lấy hết dòng ≥ ngưỡng) hoặc điểm thứ `limit` sau lọc (bỏ dòng đã sửa/xóa) lớn **chặt** hơn điểm nhỏ nhất card trả; còn lại quay về lọc ở máy chủ (`cluster_fallbacks`). Kết quả giống từng bit 200/200 câu ở mọi mức probes. Nguồn: `syngraph/compute.py` (`_best_clusters`, `_filtered`), `tests/test_card_gather.py`.
- **Số đo (4) và kết quả âm:** 1M × 768, xen kẽ 3 vòng × 200 câu, p50 ms (chọn top trên card / lọc ở máy chủ): probes 8 → 2,17 / 1,25; 16 → 2,35 / 1,50; 24 → 2,84 / 2,25; 32 → 3,08 / 3,33; 48 → 3,01 / 3,42; 64 → 3,54 / 4,16; 96 → 4,74 / 6,30. Lệnh chọn top có phí cố định ≈ 1 ms nên **chậm hơn ở ít ứng viên**; hòa vốn ≈ 32 nghìn ứng viên → ngưỡng `cluster_top_rows = 32768` (thử ngưỡng 0 cho mọi mức là sai). Chia nhỏ ở 96 probes (thủ công, ms): tìm cụm 0,30; vị trí 0,75; tải vị trí 0,19; chấm 1,77; ánh xạ dòng 0,46; lọc dòng đã đổi 0,54; `best` 0,51. Nguồn: `H:\synGraph-compare\results\big_1000000\ann_topk_ab.json` (`python -m compare.exp_topk_ab`). Số đo ở mục (1) đo lúc máy rảnh; lần chạy lại `compare.big_ann` lúc máy bận chậm 1,5–1,8× (nhiều phiên cùng dùng card/CPU) nên chỉ so sánh trong cùng một lần đo xen kẽ.
- **Bẫy (lớp có hai định nghĩa cùng tên):** `GpuCompute` định nghĩa `forget` và `drop_mirrors` hai lần; bản sau ghi đè bản trước. Hai hàm tôi thêm cho bản sao xếp theo cụm thành mã chết nên bản sao (≈ 3,07 GB) không bao giờ được giải phóng. Phát hiện bằng test thất bại trước khi sửa (`test_ordered_copy_is_freed_with_the_field_and_the_mirrors`). Khi thêm hàm vào lớp lớn, tìm `def tên` trước.
- **Nguyên lý (5) — đọc nhiều tiến trình bằng máy dự phòng sẵn có (không viết lại máy chủ):** trần ≈ 3.000 lượt/giây của đi liên kết là của một tiến trình (GIL, thư viện HTTP chuẩn). Mỗi máy dự phòng (`server/replica.py`) là một tiến trình riêng nên đọc tăng theo số tiến trình. Phương pháp: 20.000 bản ghi (chỉ để vừa RAM nhiều bản sao; phí mỗi yêu cầu ở máy chủ không phụ thuộc N), 12 tiến trình gọi vòng kín (mỗi tiến trình một kết nối), mỗi cấu hình đo 2 lần lấy lớn nhất, 6 giây, CPU. Kết quả (lượt/giây, đi liên kết / đường ngắn nhất): 1 tiến trình 2.833 / 1.919; 2 riêng lẻ 5.863 / 3.872; 4 riêng lẻ 12.169 / 6.182; máy chính + 2 máy dự phòng thật 10.047 / 4.587 (một tiến trình lần này 3.392 / 1.881). Ghi ở máy chính thấy ở máy dự phòng sau 175–229 ms (`poll_seconds` 0,2); máy dự phòng trả 409 khi ghi. Nguồn: `H:\synGraph-compare\results\big_20000\readers.json`, `farm.json`; lệnh `python -m compare.exp_readers`, `python -m compare.exp_farm`. Lượt thử này dùng các cổng riêng và có thể bị giới hạn một phần ở phía gọi (CPU máy đo 24–33%). Xem [lượt chia tải qua một cổng ở một triệu nút](#đọc-đồ-thị-trên-một-cổng-khi-nhiều-người-hỏi-2026-12-17).
- **Số đo (6) — kích thước kho 200 nghìn / 500 nghìn / 1 triệu** (cùng máy, `compare.big --system syngraph_cuda`, p50 ms; `H:\synGraph-compare\results\big_{200000,500000,1000000}\syngraph_cuda.json`): quét hết 6,5 / 6,1 / 9,5; tìm có lọc 1% 2,16 / 2,07 / 2,51; đi 2 bước 0,37 / 0,58 / 0,32; đường ngắn nhất 0,53 / 0,66 / 0,51; sửa 11,8 / 15,1 / 24,5; thêm 4,0 / 7,3 / 11,2; xóa 4,4 / 7,8 / 12,0; RAM 1.044 / 2.357 / 4.565 MB (≈ 4,5 KB mỗi bản ghi). Đi liên kết và đường ngắn nhất không phụ thuộc N; ghi và RAM tăng gần tuyến tính. **10 triệu không đo được** (30,7 GB vector, card 12 GB, 47,7 GB RAM dùng chung với phiên khác); ước tính quét hết ≈ 90 ms (nếu vừa card), ghi ≈ 200 ms, RAM ≈ 45 GB, nên cần chỉ mục gần đúng và bản nén int8. Tìm gần đúng 200 nghìn/500 nghìn (447/707 cụm, `ann_447.json`, `ann_707.json`): 96 cụm đúng 99,35% / 99,25%, 2,0 / 3,7 ms; số ở ít cụm nhiễu nặng (máy bận), không dùng suy xu hướng. Dựng liên kết 299 / 975 / 1.237 s không đo sạch.
- **Số đo (7) — 10 triệu × 768 chiều, tìm đúng 100% bằng bản nén int8 trên card** (dữ liệu tổng hợp, hạt giống 7/8, RTX 4070 12 GB, i5-13600K, 2026-12-16; `bench/scale_10m_bench.py` → `results/scale_10m.json`): vector gốc 28,6 GiB trên đĩa, bản nén 7,23 GiB trên card; lần tìm đầu 345 giây (đọc đĩa), 1 câu 92,5 ms, lô 8 616 ms, lô 64 4.888 ms (13 câu/giây, tỉ lệ thẳng với số câu), 184–222 bản ghi tính lại/câu, cùng khóa và thứ tự với NumPy quét hết. **Kết quả âm tính:** ước tính trước đó (≈ 100 câu/giây ở 64 người) sai 8 lần vì lô không còn chia sẻ chi phí ở quy mô này; nguyên nhân chưa profile (nghi bộ chọn top-k từng câu). Chi tiết: `results/compare_1m.md` mục 9.
- **Bẫy:** dùng `str.replace('', ...)` với chuỗi cũ rỗng (do `index()` trúng phương thức lớp cha) làm hỏng cả tệp `compute.py` khi sửa; luôn kiểm đúng một chỗ khớp. Chạy kiểm thử bằng `python -m unittest discover -s tests -p "test_x.py"` (lệnh `unittest tests.test_x` lỗi `ModuleNotFoundError: support`).

## Nối thẳng tìm vector → duyệt → xếp hạng lại trên card (2026-12-16)
Nguồn: `results/retrieve.md`, `results/card_retrieve_200000.json`, `bench/card_retrieve_bench.py`, mã `syngraph/card_retrieve.py`, `syngraph/card_walk.py` (`job`/`step`/`patch`), `syngraph/card_top.py` (`reduce`), `tests/test_retrieve.py`.
- **Nguyên lý:** đầu ra của mỗi giai đoạn được một kernel nhỏ đổi thành đúng dạng đầu vào của giai đoạn sau ngay trên bộ nhớ card (điểm float32 → số double dạng hai từ 32-bit bằng phép dịch bit, không mất mát), nên danh sách trung gian không qua CPU. Độ giống của nút đi tới cộng theo đúng thứ tự chiều như đường chấm điểm chính nên giống từng bit.
- **Phương pháp:** 200k × 768, hạt giống 1, k=16, i5-13600K, RTX 4070 (driver 610.88), Windows 11, Python 3.14.5, NumPy 2.5.4; so với ghép từng bước cũng chạy trên card; trung vị 9 lần (5 ở lô 1.000).
- **Số đo:** lô 8: 9,8 → 4,9 ms; lô 64: 55,4 → 16,0; lô 1.000: 825 → 210; giống từng bit ở cả 10 cấu hình.
- **Kết quả âm:** một câu lẻ nối thẳng chậm hơn (3,80 so với 3,34 ms) nên ngưỡng mặc định `retrieve_batch=2`. Nguyên nhân chưa profile (nghi phí cố định của các lệnh kernel thêm vào).
- **Giới hạn:** chưa đo ở 1 triệu, chưa đo qua HTTP, dữ liệu tổng hợp.

## Một câu duyệt lớn song song trên card, dừng sớm (2026-12-16)

Nguồn: [results/card_front.md](../results/card_front.md), `results/card_front_200000.json`, `bench/card_front_bench.py`, `syngraph/card_front.py`, `tests/test_card_front.py`.

- **Nguyên tắc:** (1) song song theo (nút cha, quan hệ) khi mở rộng và theo ứng viên khi chọn lọc, không theo câu; (2) bỏ trùng và giữ đúng thứ tự "gặp trước thắng" bằng ba lượt `atomic_max` (điểm cao, điểm thấp, vị trí đảo) vì Synbit chỉ có atomic 32 bit; (3) chọn top trên card bằng biểu đồ 16 bit mỗi lượt trên khóa (điểm, số dòng), máy chủ chỉ sắp xếp phần đứng đầu; (4) dừng sớm chính xác nhờ cận trên độ mạnh 1,003 và giảm điểm theo bước.
- **Số chính** (200.000 bản ghi, 24 chiều rải đều, K=16, ngưỡng 0,3, hạt ngẫu nhiên 1, RTX 4070): câu 5,2 triệu ứng viên ước tính: CPU Python 2.414 ms, card đi hết 92 ms, card dừng sớm 6,5 ms; số nút xét 199.888 → 1.596.
- **Kết quả âm:** (1) một luồng mỗi câu chậm hơn CPU ở mọi cỡ một câu đã đo (0,5–23 ms so 0,2–10 ms) và không chạy được từ ước tính ~20.000; (2) nhiều luồng thua một luồng mỗi câu ở lô nhiều câu vừa (64 câu: 244 so 22 ms) vì làm lần lượt, nên chỉ dùng cho câu lẻ hoặc câu cách kia không nhận; (3) ước tính số ứng viên quá cao trên đồ thị chụm cụm (0,31 ms CPU so 3,3 ms card); (4) đo thời gian dưới vài chục ms bị nhiễu do card hạ xung khi rảnh (240–2.490 MHz), một lần đo lô 64 câu ra 4.061 ms so 326–474 ms các lần khác.
- **Chưa làm:** gộp nhiều câu lớn vào một lần chạy; so với Neo4j/Milvus cho câu duyệt lớn; so với CPU viết bằng mã máy (chỉ mới so với bản tham chiếu Python).

## Đọc đồ thị trên một cổng khi nhiều người hỏi (2026-12-17)

- **Nguyên tắc.** Chia kết nối mới cho nhiều tiến trình trên cùng một máy. Bản sao chỉ trả lời câu đọc đồ thị tại chỗ khi đã áp dụng tới số thao tác mà tiến trình chính công bố. Câu đọc đến sau lần ghi đã báo thành công nhận dữ liệu mới kể cả khi bản sao còn chậm. Tách luồng nghe kết nối khỏi luồng làm phép tính như cũ, nhưng trên bản sao bỏ lượt chuyển yêu cầu qua một luồng làm việc riêng. Mọi thao tác trên một bản sao vẫn thực hiện lần lượt. Nguồn `server/readers.py`, `server/app.py`, `tests/test_readers.py`.
- **Giảm công cho từng câu tìm đường.** Kiểm tra hiệu lực của chỉ mục bằng các phiên bản đã có thay cho đếm nút đang sống. Khi tìm từ hai đầu, tái dùng mảng đánh dấu, lọc nút theo tầng trước khi bỏ trùng và chỉ dựng phần đường cần thiết. Kết quả phải giữ nguyên dãy nút được chọn khi nhiều đường ngắn bằng nhau. Kiểm bằng tìm theo chiều rộng từ một đầu trên đồ thị ngẫu nhiên, đồ thị có cạnh lặp và nhiều đường bằng nhau. Nguồn `syngraph/graph.py`, `syngraph/store.py`, `tests/test_bidirectional_path.py`.
- **Bộ nhớ và lỗi tải đồng thời.** Kiểm CRC lúc mở bản sao vẫn đọc toàn bộ tệp. Sau kiểm tra, bản sao trên Windows trả các trang nhớ đó cho hệ điều hành. Ở cuối phép đo, 6 bản sao cộng tiến trình chính dùng tổng 5.005 MiB, so với 9.453 MiB ở lượt cũ chỉ thêm 2 bản sao. Mỗi bản sao cần đủ chỗ trên đĩa. Kiểm thử yêu cầu đồng thời phát hiện cổng nội bộ của máy chính từ chối kết nối vì hàng chờ thư viện mặc định quá ngắn. Đã dùng sức chứa hàng chờ hệ điều hành như cổng ngoài và chạy lại kiểm thử. Nguồn `syngraph/system.py`, `server/readers.py`, `tests/test_readers.py`.
- **Phép đo tái hiện được.** Windows 11 Enterprise build 26300, i5-13600K, Python 3.14.5, NumPy 2.5.5, chỉ CPU, hai luồng BLAS. Cohere 1 triệu nút × 768 chiều, 15.279.516 cạnh có hướng, hạt giống 7, 1.000 nút bắt đầu và 200 cặp giới hạn 6 bước. Người gọi trên cùng máy, kết nối giữ mở trong 6 giây, tối đa 4 tiến trình phát tải. Với 64 người, 6 tiến trình đọc đạt 21.649 câu đi 2 bước và 18.109 câu tìm đường mỗi giây, p95 tương ứng 5,90 và 4,50 ms. Đối chiếu sau phép đo đúng cả 1.000 tập kết quả đi liên kết (trọng số trong sai số `1e-6`) và 200 số bước ngắn nhất. Nguồn và lệnh chạy ở [mục 10 của báo cáo](../results/compare_1m.md#10-đọc-đồ-thị-khi-nhiều-người-hỏi) và `H:\synGraph-compare\results\big_1000000\floor_cpu_readers6_optimized.json`.
- **Lặp phép đo và giới hạn.** Lượt lặp ở 64 người đạt 20.933 câu đi 2 bước/giây (p95 6,29 ms) và 16.890 câu tìm đường/giây (p95 6,19 ms). Lượt Neo4j Community 2026.11.0 trước đó đạt 4.480 và 11.518 câu/giây. Lượt Neo4j có 8 tiến trình phát tải và chạy trong Docker với 7 GB RAM, nên cần giữ cả cấu hình và thời điểm đo khi trích tỷ lệ. Chưa đo mức tải xen kẽ đọc với ghi hay đồ thị có phân bố bậc khác. Nguồn `H:\synGraph-compare\results\big_1000000\floor_cpu_readers6_optimized_rerun.json`, `neo4j.json` trong cùng thư mục và [báo cáo so sánh](../results/compare_1m.md).
