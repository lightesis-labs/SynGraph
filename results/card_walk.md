# Duyệt nhiều bước và tìm kiếm trên card (2026-12-14)

**Cách đo:** `python bench/card_walk_bench.py 200000 --dim 768 --output results/card_walk_200k.json`. 200.000 bản ghi × 768 chiều, dữ liệu cụm của `card_walk_bench.py:data`, K=16, ngưỡng 0,8, 2 bước, bảng dựng gần đúng `Ivf` (576 s). Trung vị 5 lần sau lần đầu (lần đầu: nạp kernel, chép bảng lên card). RTX 4070, i5-13600K, Windows 11, Python 3.14, NumPy 2.5; card dùng chung nên số lệch vài chục phần trăm. Cột "giống CPU": kết quả card bằng đúng kết quả CPU (khóa, điểm, đường đi).

| Việc | CPU | Card | Giống CPU |
|---|---|---|---|
| `expand_many` 1 tập | 0,11 ms | 0,50 ms | có |
| 8 tập | 0,83 ms | 0,63 ms | có |
| 100 tập | 10,3 ms | 2,1 ms | có |
| 1.000 tập | 114,7 ms | 18,3 ms | có |
| 10.000 tập | 1.011 ms | 281 ms | có |
| 1.000 tập, 4 bước | 204 ms | 40 ms | có |
| 1.000 tập, kèm đường đi | 151 ms | 102 ms | có |
| 20 tập, lọc thuộc tính 1/4 | 2.158 ms | 2,6 ms | cùng khóa |
| `search` ngưỡng 0,01 (8 câu) | 232 ms | 20,5 ms | — |
| `search` ngưỡng 0,8 (8 câu) | 218 ms | 29,5 ms | — |
| `search_many` 64 câu, `fast` | 153 ms | 27 ms | — |

**Thấy được:**
- Một tập hạt giống lẻ: CPU nhanh hơn (0,11 so với 0,50 ms) vì bảng nằm sẵn trong RAM và mỗi lần gọi card tốn phí cố định; vì thế mặc định chỉ dùng card khi lô ≥ 8 tập (`walk_batch`). Từ 100 tập trở lên card nhanh hơn 5–6 lần.
- Có `paths=True`, đường đi nay giải mã cả lô bằng NumPy một lần (trước đây từng dòng bằng Python: lô 10.000 tập kèm đường đi mất 2,6 s, trong đó 1,6 s là giải mã); còn lại phần Python dựng từ điển đường đi, nên lợi chỉ 1,5 lần.
- Lọc thuộc tính che phần lớn danh sách: card tính lại danh sách bị che ngay trên card thay vì quét từng danh sách trên CPU (2,2 s → 2,6 ms ở lô 20 tập; lần đầu 1,4 s để nạp kernel và dựng bản sao).
- Kết quả âm: một lệnh `expand` đơn lẻ NHỎ trên card không nhanh hơn CPU. Câu lớn thì khác: từ 2026-12-16 một câu lớn được nhiều luồng cùng làm, nhanh hơn hàng trăm lần ([card_front.md](card_front.md)).

Tái hiện: cùng lệnh trên; kiểm từng bit bằng `python -m unittest discover -s tests -p "test_card_w*.py"`.
