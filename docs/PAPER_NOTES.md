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
- **Cách làm.** `search_many()` mặc định gọi `search()` từng câu, giống từng bit. Với `fast=True` nó tính điểm cả lô bằng một phép nhân ma trận rồi chọn kết quả cho từng câu.
- **Số đo (CPU, Windows 11, i5-13600K):** 20.000 bản ghi × 1024 chiều, 512 câu hỏi, trung vị 3 lần: vòng lặp `search()` 2,85 s; `search_many()` mặc định 4,11 s (chậm hơn vòng lặp, do chi phí gọi lặp lại, chưa tối ưu); `fast=True` 0,278 s, nhanh 10,3 lần so với vòng lặp, khóa kết quả giống hệt. Nguồn: bench/search_many_bench.py → results/search_many.json.
- **Vì sao có cờ `fast`:** nhân theo lô làm tròn số thực khác nhân từng câu (lệch khoảng 1e-7 ở độ giống). Theo nguyên tắc của dự án, thay đổi kết quả chỉ được là tuỳ chọn lúc chạy, nên mặc định giữ nguyên bit. Kiểm thử so khóa đúng thứ tự, độ giống lệch tối đa 1e-6 cho đường `fast`. Nguồn: tests/test_search_many.py.
- **Chưa đo:** trên card (GPU). Đường lô trên card đã có sẵn trong compute nhưng chưa đo cho đường `search_many`.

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
