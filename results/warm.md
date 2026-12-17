# Làm ấm lúc khởi động: câu hỏi đầu tiên và lần ghi đầu tiên

Nguồn thô: `results/warm.json`. Chạy lại: `OPENBLAS_NUM_THREADS=6 SYNBIT_PATH=<synbit> python bench/warm_bench.py 20000`.

## Cách đo
Mỗi dòng chạy trong **tiến trình mới** (không dùng bộ nhớ đệm của lần trước trong cùng tiến trình): mở kho đã có 20.000 bản ghi (1024 chiều, seed 7, K=16) rồi hỏi 6 câu tìm theo vector và ghi 1 bản ghi. "Ấm" = gọi `store.warm()` ngay sau khi mở (máy chủ làm việc này lúc khởi động, tắt bằng `"warm": false`). i5-13600K, RTX 4070, Windows 11, Python 3.14.5, NumPy 2.5.5, 6 luồng BLAS. Chỉ chạy một lần mỗi dòng; máy dùng chung với phiên khác nên số lệch vài chục phần trăm. Đĩa: máy dev, hệ điều hành có thể đã giữ tệp trong bộ nhớ đệm (chưa đo trường hợp đĩa nguội hẳn).

## Kết quả (ms, trừ khi ghi khác)
| Đường tính | Ấm? | Thời gian làm ấm | Câu hỏi đầu | Câu hỏi sau (trung vị) | Lần ghi đầu |
|---|---|---|---|---|---|
| cpu | không | 0 | 4,1 | 3,9 | 17,9 |
| cpu | có | 0,011 s | 4,2 | 4,1 | 20,0 |
| compressed | không | 0 | 557 | 56 | 1344 |
| compressed | có | 1,1 s | 35 | 36 | 143 |
| cuda | không | 0 | 397 | 0,72 | 800 |
| cuda | có | 1,2 s | 0,81 | 0,67 | 9,1 |

- Với card: câu hỏi đầu từ 397 ms xuống 0,8 ms, lần ghi đầu từ 800 ms xuống 9 ms; trả giá 1,2 s lúc khởi động.
- Với CPU thuần: không có lợi (mở kho đã đọc toàn bộ vector để kiểm tra độ dài nên dữ liệu đã nằm sẵn trong bộ nhớ).
- Bản nén: ấm đỡ rất nhiều nhưng vẫn chậm hơn CPU (xem results/scale.md).

## Phát hiện trong lúc đo (kết quả âm → đã sửa)
Lần đo đầu cho thấy **lần ghi đầu sau khi mở vẫn mất 1,7-2,3 s** dù đã làm ấm. Nguyên nhân: mở lại kho chỉ chừa đúng số dòng đang có, nên bản ghi mới đầu tiên làm bảng nở gấp đôi, ánh xạ lại tệp và dựng lại toàn bộ bản sao trên card. Sửa: khi mở chừa thêm 1/4 chỗ. Sau sửa lần ghi đầu còn 9 ms (card). Khi kho đầy chỗ chừa, lần nở kế tiếp vẫn gây một lần dựng lại ban sao (chưa làm mượt; ở 100.000 bản ghi chắc vài giây).

## Đọc trước từ đĩa (thêm 2026-12-15)
`store.warm()` nay mặc định đọc trước vector nằm trên đĩa (`EdgeStore.prefetch`, nhiều luồng chạm các khối 16 MB) rồi mới chạy câu hỏi thử; `warm(graph=True)` dựng sẵn chỉ mục đồ thị. Kiểm thử: `tests/test_warm_prefetch.py` (đọc đủ mọi dòng, không đổi dữ liệu).

**Chưa đo lợi ích trên đĩa nguội.** Windows không cho xóa bộ nhớ đệm tệp mà không có công cụ ngoài (RAMMap) nên mọi lần đo trên máy này đều đọc từ bộ nhớ đệm; đo thời gian chạm tệp lúc đó chỉ cho biết chi phí đường nóng. Lý do tin vào lợi ích: đo ổ đĩa riêng ở [disk_read.md](disk_read.md) cho thấy đọc song song nhanh 5–7 lần đọc lần lượt. Mở kho đã tự đọc hết vector một lần (kiểm CRC), nên prefetch chủ yếu có ích khi hệ điều hành đã thải bộ nhớ đệm giữa lúc mở và lúc dùng.
