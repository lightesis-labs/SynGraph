# Một câu duyệt lớn chạy song song trên card, có dừng sớm (2026-12-16)

Trước đây card chỉ chia việc theo câu hỏi (mỗi câu một luồng, `card_walk.py`): nhiều câu nhỏ thì nhanh, còn một câu lớn thì chậm hơn CPU, lớn nữa thì không chạy được. Nay một câu lớn được chia theo từng nút cha và từng ứng viên cho hàng triệu luồng cùng làm (`syngraph/card_front.py`). Kết quả (khóa, điểm, đường đi, thứ tự khi bằng điểm) giống hệt từng bit với bản CPU.

## Cách đo

`python bench/card_front_bench.py 200000 --dim 24 --output results/card_front_200000.json` (cần `SYNBIT_PATH`). 200.000 vector đơn vị rải đều, 24 chiều, hạt ngẫu nhiên 1; K=16, ngưỡng 0,3, giảm điểm mỗi bước 0,9 (hai hàng cuối 0,5), giữ 100 kết quả; bảng dựng gần đúng `Ivf`. Dữ liệu rải đều làm số nút tới được tăng theo cấp số nhân qua mỗi bước. Trung vị 5 lần sau lần đầu (CPU đo 1 lần). RTX 4070 12 GB (driver 610.88), i5-13600K, Windows 11, Python 3.14.5, NumPy 2.5.4. Mỗi hàng đều kiểm kết quả các cách bằng nhau. CPU ở đây là bản tham chiếu viết bằng Python (`traverse.py`), cũng là đường mà một lệnh `expand()` đi trước thay đổi này.

## Một câu (ms)

"Ước tính" = số ứng viên nhiều nhất câu đó có thể xét qua các bước; "rộng" = số nút đi tiếp mỗi bước (`beam`).

| Câu hỏi | Ước tính | CPU | Card, một luồng | Card, nhiều luồng, đi hết | Card, nhiều luồng, dừng sớm | Mặc định tự chọn |
|---|---|---|---|---|---|---|
| 1 hạt, rộng 8, 2 bước | 72 | 0,23 | 1,07 | 3,0 | 1,5 | 0,08 (CPU) |
| 1 hạt, rộng 64, 3 bước | 1.296 | 1,3 | 2,8 | 1,7 | 2,4 | 0,89 (CPU) |
| 10 hạt, rộng 256, 3 bước | 6.816 | 6,7 | 23 | 2,4 | 1,3 | 1,7 |
| 1 hạt, rộng 1.000, 4 bước | 20.368 | 28 | không chạy được | 4,5 | 2,0 | 2,0 |
| 100 hạt, rộng 1.000, 4 bước | 49.600 | 101 | không chạy được | 4,5 | 2,1 | 1,4 |
| 1.000 hạt, rộng 10.000, 4 bước | 496.000 | 616 | không chạy được | 16 | 5,3 | 5,6 |
| 100 hạt, rộng 100.000, 6 bước | 5,2 triệu | 2.414 | không chạy được | 92 | 6,5 | 4,7 |
| 1 hạt, rộng 1.000, 8 bước, giảm 0,5 | 84.368 | 233 | không chạy được | 28 | 4,5 | 4,4 |
| 100 hạt, rộng 10.000, 8 bước, giảm 0,5 | 987.200 | 1.208 | không chạy được | 47 | 3,0 | 3,7 |

- Câu lớn nhanh hơn CPU khoảng 100–500 lần; riêng việc chia luồng (không dừng sớm) đã nhanh hơn 25–40 lần.
- Dừng sớm bỏ được phần lớn việc: hàng 100.000 xét 1.596 nút thay vì 199.888.
- Xung nhịp card dao động 240–2.490 MHz giữa các lần đo (card tự hạ khi rảnh), nên các số dưới vài chục ms lệch tới hai lần. Qua ba lần chạy, tỉ lệ ở câu lớn vẫn cùng bậc.

## Dừng sớm không đổi kết quả vì sao

Điểm chỉ có thể giảm theo công thức `điểm cha × độ mạnh × giảm mỗi bước`, độ mạnh không quá 1,003 (tích vô hướng hai vector đơn vị có sai số cho phép; trọng số liên kết luôn ≤ 1). Khi đã đủ số kết quả mà cận trên của mọi nút cha hiện tại, tính tiếp tới bước cuối, vẫn thấp hơn kết quả đứng cuối thì không nút nào phía sau chen vào được. Ở bước cuối, ứng viên thấp hơn mức đó cũng bị bỏ ngay trên card. Lợi ích phụ thuộc câu hỏi: nếu giảm mỗi bước = 1 và độ giống đều sát 1 thì không dừng được (không lợi, cũng không sai).

## Một lô nhiều câu (ms)

| Câu trong lô | 8 câu: một luồng/câu | 8 câu: nhiều luồng, lần lượt | 64 câu: một luồng/câu | 64 câu: nhiều luồng, lần lượt |
|---|---|---|---|---|
| 4 hạt, rộng 64, 3 bước | 9,5 | 30 | 22 | 244 |
| 1 hạt, rộng 256, 3 bước | 27 | 27 | 71 | 218 |
| 10 hạt, rộng 256, 3 bước | 62 | 30 | 159 | 245 |
| 1 hạt, rộng 1.000, 4 bước | không chạy được | 49 | không chạy được | 474 |

Vì vậy lô từ 8 câu trở lên vẫn đi cách một luồng mỗi câu; chỉ câu nào cách đó không nhận mới chuyển sang nhiều luồng.

## Cách tự chọn (`GpuCompute`)

- Lô ≥ `walk_batch` (8) câu: mỗi câu một luồng.
- Câu có ước tính ≥ `front_size` (4.000) mà chưa được làm: nhiều luồng, từng câu một.
- Còn lại: CPU. Với một câu, trên đồ thị nở rộng, hai bên ngang nhau ở ước tính khoảng 2.000–4.000.
- `store.expand()` nay cũng theo cách chọn này (trước đây luôn chạy CPU).

## Giới hạn

- Ước tính là cận trên. Đồ thị chụm thành cụm nhỏ (mỗi cụm ~20 bản ghi) thì câu "rộng" thật ra chỉ tới vài chục nút: CPU mất 0,31 ms còn card 3,3 ms. Thiệt vài ms ở trường hợp này, đổi lại câu nở rộng thật được lợi hàng trăm đến hàng nghìn ms. Chỉnh bằng `front_size`.
- Câu lớn làm lần lượt từng câu; chưa gộp nhiều câu lớn vào một lần chạy.
- Máy chủ vẫn sắp xếp vài nghìn (tới hai lần `beam`) ứng viên đứng đầu mỗi bước và giữ danh sách kết quả.
- Một bước cần hơn 1 GiB cho ứng viên, hoặc một danh sách liên kết dài hơn 8 triệu, thì chạy trên CPU.

## Kiểm

`python -m unittest discover -s tests -p test_card_front.py`: so với CPU có lọc, danh sách bị cắt, bằng điểm, liên kết, trọng số học được, tìm ngưỡng nhiều lượt, dừng sớm, lô lẫn lớn nhỏ. Toàn bộ 520 phép thử đạt (bỏ qua 4).
