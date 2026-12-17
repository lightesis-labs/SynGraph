# PageRank giữ vòng trên card, nhiều xung cùng lúc, lớp năng lượng

Ngày đo: 2026-12-15. Máy: RTX 4070 (driver 610.88), Python 3.14.5, NumPy 2.5.4, Synbit ở `H:/SynBit`.
Card rảnh khi đo (`nvidia-smi` báo 0%). Hạt giống dữ liệu 7. Trung vị của 5 lần sau 1 lần chạy làm ấm.

Chạy lại: `SYNBIT_PATH=H:/SynBit python bench/pulse_bench.py 100000 1000000 --out results/pulse_energy.json`
(số liệu thô: [pulse_energy.json](pulse_energy.json)). Dữ liệu: mỗi nút 16 cạnh ra, thêm một nút "hub"
(nút 0 nhận cạnh từ 1/50 số nút: bậc vào 2.025 ở 100k, 20.012 ở 1M).

## Đã làm
1. **PageRank giữ vòng trên card.** Cả vòng lặp, tổng khối lượng nút cụt và kiểm tra hội tụ đều chạy trên card.
   Máy chủ chỉ đọc cờ dừng mỗi 4 vòng.
2. **Nhiều xung cùng lúc** (`store.pagerank_many`): mỗi cột là một bộ hạt giống (PageRank cá nhân hóa).
   Bảng cạnh chỉ đọc một lần cho cả nhóm cột. Mỗi cột dừng riêng; cột đã dừng được giữ nguyên nên kết quả
   bằng đúng khi chạy riêng cột đó.
3. **Chia cạnh nút lớn** (`split_hubs=N`, tùy chọn): nút có hơn N cạnh vào được chia cho nhiều luồng, rồi cộng lại.
4. **Lớp năng lượng** (`syngraph.Energy`): tín hiệu lan theo cạnh, mỗi bước giảm dần, có độ biến thiên (gradient)
   và số lần chạm. Dùng số nguyên cố định (1 = 4096, trần 65535), nên cộng theo thứ tự nào cũng ra cùng kết quả.
   Vì vậy cách "kéo" (mỗi nút đọc cạnh vào) và cách "đẩy" (cộng nguyên tử) cho **từng bit giống nhau**, và giống NumPy.

## Số đo (ms)

| | 100.000 nút (1,6 triệu cạnh) | 1.000.000 nút (16 triệu cạnh) |
|---|---:|---:|
| PageRank 20 vòng, một xung | 16,3 | 134 |
| ...có `split_hubs=256` | 15,0 | 111 (nhanh hơn 17%) |
| `pagerank_many` 1 cột | 14,8 | 135 |
| `pagerank_many` 8 cột (mỗi cột) | — | 450 (56,3) |
| `pagerank_many` 16 cột (mỗi cột) | 42,9 (2,7) | 910 (56,9) |
| `pagerank_many` 64 cột (mỗi cột) | 168 (2,6) | — |
| Năng lượng, 1 bước, đẩy (thưa / dày) | 0,24 / 0,31 | 1,57 / 1,32 |
| Năng lượng, 1 bước, kéo (thưa / dày) | 0,50 / 0,50 | 25,6 / 5,3 |
| Năng lượng, 1 bước, NumPy | 24 | 347 |

- Nhiều xung: ở 100k mỗi xung rẻ hơn 5,5 lần so với chạy riêng; ở 1M rẻ hơn khoảng 2,4 lần (dữ liệu đã lớn,
  bộ nhớ là giới hạn).
- Năng lượng: một bước trên card nhanh hơn NumPy khoảng 100 lần (100k) đến 250 lần (1M).
- Số cũ để so (không có hub, bản cũ): 100k 52 ms, 1M 716 ms (`results/graph.md`). Đồ thị mới có hub nên
  **không so thẳng được**; bản mã cũ đã bị ghi đè nên không đo lại cùng phiên.

## Phát hiện
- **Chi phí thật của PageRank không nằm ở kernel.** Kernel chỉ tốn ~1,6 ms/vòng ở 1M (~32 ms cho 20 vòng).
  Phần còn lại là tính sẵn trên CPU (đếm bậc, đếm nút cụt: 250–300 ms mỗi lần gọi) và sắp xếp top-k trên 1 triệu dòng
  (100–200 ms). Đã sửa bằng cách nhớ lại kết quả tính sẵn theo chỉ mục đồ thị và dùng `partition` rồi chỉ sắp xếp ứng viên.
- **"Đẩy" thắng "kéo" ở mọi mức dày**, kể cả khi 100% nút hoạt động (1M: 8,5 ms so 16,4 ms; 100k: tương đương).
  Nên chế độ `auto` luôn chọn đẩy. Ngưỡng cũ "đẩy khi < 1/8 nút hoạt động" bỏ đi (và bỏ luôn bước đếm nút).
- **Chưa giải thích được:** "kéo thưa" ở 1M luôn chậm (25 ms) hơn "kéo dày" (5 ms) qua hai lần đo. Chế độ này không còn là mặc định.

## Hạn chế và cái giá
- **Kết quả PageRank mặc định lệch bit cuối so với bản cũ** (float32): tổng khối lượng nút cụt và tổng |Δ| nay cộng theo khối trên card,
  thứ tự cộng khác bản cũ chạy trên CPU. Card và SynBit-CPU vẫn **giống từng bit** với nhau (có test, cả khi chia hub).
  So với NumPy: lệch dưới 2e-5.
- **`split_hubs` đổi thứ tự cộng** nên mặc định tắt; chỉ bật chủ động (lệch dưới 1e-5 so với không chia).
- **Sàn lượng tử hóa của lớp năng lượng:** năng lượng dưới ~1/4096 biến mất. Với suy giảm 0,9 và 16 cạnh ra,
  sau 12 bước còn 82k/100k và 144k/1M nút hoạt động. Muốn tín hiệu đi xa hơn thì tăng `gain` hoặc dùng suy giảm chậm hơn.
- Mỗi nút tối đa 65.535 cạnh vào (tràn số nguyên 32 bit khi cộng); vượt thì báo lỗi.
- Số đo dao động vài chục phần trăm giữa các lần (card dùng chung); một lần đo từng ra "kéo thưa" 6 ms, hai lần sau ra 25 ms.
- Chưa đo trên đồ thị thật; chưa có đường máy chủ HTTP cho `pagerank_many`/`Energy`.
- Chưa kiểm chứng "lớp năng lượng làm câu trả lời tốt hơn" (điều kiện của giai đoạn P3 trong `docs/LO_TRINH.md`): mới có công cụ và tốc độ.

## Kiểm thử
`tests/test_pagerank_many.py` (16), `tests/test_energy.py` (21): nhiều cột == gọi lẻ chính xác; card == CPU từng bit;
năng lượng kéo/đẩy/NumPy == bản Python thuần số nguyên; cột dừng độc lập; top-limit là tiền tố của thứ tự đầy đủ.
