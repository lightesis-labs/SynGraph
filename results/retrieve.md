# Tìm vector → duyệt đồ thị → xếp hạng lại, nối thẳng trên card (2026-12-16)

`store.retrieve(vector, trường, limit)` và `store.retrieve_many(...)` làm ba việc trong một lời gọi: tìm `seeds` bản ghi giống câu hỏi nhất, đi tiếp từ chúng trên đồ thị, rồi xếp hạng lại cả hai nhóm (gộp theo thứ hạng, tùy chọn bớt trùng ý). Máy chủ: `POST /search/graph`.

## Trên card đường đi thế nào

1. Card tính điểm và chọn hạt giống.
2. Một kernel ghi hạt giống thẳng vào bộ đệm đầu vào của bước duyệt.
3. Bước duyệt chạy trên card.
4. Một kernel tính độ giống cho từng bản ghi vừa đi tới, đọc thẳng danh sách của bước duyệt.

Danh sách hạt giống và danh sách đi tới **không vòng về CPU** giữa các bước; chỉ tải về một lần ở cuối. Gộp thứ hạng và bớt trùng ý vẫn chạy trên CPU (dưới 0,1 ms một câu, xem [rerank.md](rerank.md)).

## Số đo

200.000 bản ghi × 768 chiều (vector tổng hợp chia cụm, hạt giống 1), 16 láng giềng, `limit=10`, `min_score=0.01`. i5-13600K, RTX 4070 12 GB (driver 610.88), Windows 11, Python 3.14.5, NumPy 2.5.4. So với cách ghép từng bước rời (tìm, duyệt, chấm, mỗi bước tải về CPU) **cũng chạy trên card**, cùng kho. Thời gian giữa của 9 lần (5 lần ở lô 1.000), không tính lần đầu.

| Trường hợp | Ghép bước rời (ms) | Nối thẳng (ms) |
|---|---|---|
| 1 câu | **3,34** | 3,80 |
| lô 2 | 4,75 | 4,38 |
| lô 4 | 6,13 | 4,88 |
| lô 8 | 9,77 | 4,86 |
| lô 64 | 55,4 | 16,0 |
| lô 1.000 | 825 | 210 |
| lô 64, 4 bước | 54,9 | 15,3 |
| lô 64, 50 hạt giống | 79,5 | 24,8 |
| lô 64, kèm đường đi + bớt trùng ý | 68,4 | 28,3 |
| lô 64, lọc còn 1/4 | 57,1 | 17,2 |

Mọi trường hợp hai cách cho kết quả **giống hệt từng bit**. Một câu lẻ nối thẳng chậm hơn chút, nên mặc định chỉ nối thẳng khi có từ 2 câu (`GpuCompute(retrieve_batch=2)`). Máy chủ tự gom các câu đang chờ cùng tùy chọn nên đông người gọi thì được hưởng phần nhanh.

## Khi nào vẫn ghép bước rời

Tìm gần đúng (`probes`), bộ lọc quá hẹp, trường vector lớn hơn bộ nhớ card dành cho nó, xin quá 256 hạt giống, hoặc lô nhỏ hơn `retrieve_batch`. Kết quả không đổi, chỉ tốc độ khác.

## Chưa đo

Kho 1 triệu trở lên; thời gian qua máy chủ HTTP; dữ liệu thật. Dựng kho 200.000 bản ghi mất 653 giây (không phải thứ đang đo).

## Cách lặp lại

```
set SYNBIT_PATH=H:\SynBit
python bench/card_retrieve_bench.py 200000 --output results/card_retrieve_200000.json
python -m unittest discover -s tests -p test_retrieve.py
```
