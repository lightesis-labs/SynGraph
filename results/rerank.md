# Xếp hạng lại: gộp RRF (`fuse`) và lọc trùng ý MMR (`diversify`)

Ngày: 2026-12-15. Mã đo: `bench/rerank_bench.py`; dữ liệu: `results/rerank.json`. Lệnh: `SYNBIT_PATH=H:/SynBit python bench/rerank_bench.py --out results/rerank.json`.

Máy: RTX 4070 (rảnh, 4%), Python 3.14.5, NumPy 2.5.4; hạt giống 7; trung vị sau 1 lần chạy nóng. Dữ liệu ngẫu nhiên.

## Kết quả

**Riêng từng hàm** (3 bảng xếp hạng, chọn 10, chạy trên CPU, ms cho một câu):

| Ứng viên mỗi nguồn | `fuse` (trước) | `fuse` (sau) | `diversify` 128 chiều | `diversify` 384 chiều |
|---:|---:|---:|---:|---:|
| 50 (mặc định) | 0,024 | 0,032 | 0,042 | 0,045 |
| 100 | 0,052 | 0,045 | 0,047 | 0,052 |
| 1000 | 0,599 | 0,323 | 0,105 | 0,177 |
| 5000 | 3,746 | 2,061 | 0,962 | 1,144 |

**Cả đường tìm lai** (100.000 bản ghi 128 chiều, 64 câu cùng lúc, mỗi câu 1 vector + 4 từ, card; ms cho cả lô 64 câu, đã dùng `fuse` mới):

| Ứng viên | Không lọc trùng ý | Lọc trùng ý (0,3) |
|---:|---:|---:|
| 50 | 166 | 175 |
| 100 | 155 | 175 |
| 1000 | 210 | 243 |

## Kết luận

- **Xếp hạng lại không phải chỗ nghẽn.** Với số ứng viên mặc định (50) hoặc 100, hai hàm cộng lại dưới 0,1 ms một câu, tức dưới 4% thời gian của lô. Phần lớn thời gian nằm ở tìm vector và tìm từ khóa.
- Ở 1000 ứng viên, `fuse` cũ tốn 0,6 ms một câu (khoảng 38 ms trong lô 64 câu, cỡ 17%). Đã viết lại bằng NumPy: nhanh gấp 1,9 lần ở 1000 và 5000 ứng viên, kết quả **giống hệt từng bit** (kiểm thử so với bản cộng từng dòng, kể cả dòng lặp trong một bảng).
- **Âm tính nhỏ:** ở 50 ứng viên bản mới chậm hơn 0,008 ms một câu (0,5 ms cho 64 câu). Giữ một đường mã duy nhất cho đơn giản.
- `diversify` đã ở dưới 0,2 ms đến 1000 ứng viên. Không tối ưu. Đưa lên card chỉ đáng khi ứng viên lên hàng chục nghìn, chưa có nhu cầu.
- Lô 1000 ứng viên chậm hơn lô 50 khoảng 45 ms, phần lớn do tìm hạng top-1000 trên card và tìm từ khóa, không phải xếp hạng lại.

## Giới hạn

- Mỗi ô đo một lần chạy (trung vị 5 đến 7 lần lặp); chưa đo trên dữ liệu thật hay tải lẫn nhiều người dùng.
- `fuse` nay nhận số dòng nguyên (trước đó nhận mọi thứ băm được); trong kho luôn là số dòng.
