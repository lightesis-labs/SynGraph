# Lọc thuộc tính: tùy chọn "lọc chọn lọc"

Ngày: 2026-12-15. Mã đo: `bench/selective_bench.py`; dữ liệu: `results/selective.json`. Lệnh: `SYNBIT_PATH=H:/SynBit python bench/selective_bench.py --count 200000 --dim 128 --cuda`.

Máy: RTX 4070, driver 610.88, Python 3.14.5, NumPy 2.5.4. Dữ liệu giả lập (vector chuẩn hóa, hạt giống 7), 200.000 bản ghi × 128 chiều. Mỗi bản ghi có một thuộc tính `bucket` (1.000 giá trị) nên bộ lọc giữ đúng tỷ lệ mong muốn. 40 câu hỏi, lấy trung vị của 7 lượt; mỗi mức so 10 câu về khóa và điểm. **Máy lúc đo còn tải 53% từ chương trình khác** (card rảnh, 4%), nên số dao động vài phần mười ms; chỉ nên tin xu hướng.

## Thay đổi

**`selective=True`** (tùy chọn lúc chạy, **không bao giờ là mặc định**): khi bộ lọc giữ ≤ 1/64 số dòng, chỉ tính điểm các dòng đó trên CPU. Bộ lọc rộng hơn vẫn quét toàn bộ.

**Thử rồi bỏ (âm tính):** thay `np.isin` dựng mặt nạ `where` bằng bảng tra "mã giá trị → được phép". Đo riêng 50 giá trị: 200.000 dòng 0,45 ms (isin) so 0,63 ms (bảng tra); 1.000.000 dòng 4,67 so 3,92 ms. Không đáng đổi nên giữ `np.isin`. Mặt nạ ở 1 triệu dòng tốn khoảng 4 ms bất kể cách làm.

**Vì sao là tùy chọn:** nhân ma trận chỉ các dòng được chọn (`m[rows] @ q`) không cho cùng từng bit với quét cả ma trận rồi lấy các dòng đó (`(q @ m.T)[rows]`): đo được 33/104k (64 chiều), 310/115k (128 chiều), 759/103k (768 chiều) điểm lệch bit cuối vì thư viện nhân chia khối khác nhau. Theo nguyên tắc của dự án, tăng tốc làm đổi kết quả chỉ được là tùy chọn lúc chạy. Khóa và thứ tự giống nhau ở mọi mức đo; điểm lệch ≤ 1,8e-7.

## Kết quả (ms cho một câu hỏi, 200.000 × 128)

| Bộ lọc giữ | Số dòng | CPU quét hết | CPU chọn lọc | Card quét hết | Card chọn lọc |
|---:|---:|---:|---:|---:|---:|
| 0,1% | 200 | 8,76 | 1,28 | 3,68 | 1,17 |
| 0,5% | 1.000 | 7,87 | 1,33 | 2,53 | 1,06 |
| 1% | 2.000 | 7,92 | 1,99 | 3,00 | 1,44 |
| 2% | 4.000 | 8,18 | 3,50 | 3,40 | 3,96 |
| 3% | 6.000 | 8,42 | 4,29 | 3,86 | 4,30 |
| 5% | 10.000 | 7,96 | 8,60 | 4,83 | 4,20 |
| 10% | 20.000 | 9,25 | 7,98 | 3,10 | 3,02 |

(Từ 5% trở lên cột "chọn lọc" thực ra quét toàn bộ vì vượt 1/64; hai cột chỉ khác nhau do nhiễu.)

## Kết luận

- Bộ lọc hẹp (≤ 1%): nhanh hơn 3–7× trên CPU và 2–3× trên card, vì card đã rất nhanh nên lợi ít hơn.
- Điểm hòa vốn trên card là khoảng 2% ở 200.000 × 128; chiều lớn hơn làm quét đắt hơn nên điểm hòa vốn dịch lên. Ngưỡng 1/64 là ngưỡng thận trọng cho cả hai máy tính, chưa đo ở 1 triệu × 768.
- **Chưa làm:** chỉ mục đảo (danh sách dòng theo từng giá trị) để khỏi quét hết mã khi dựng mặt nạ; ở 1 triệu dòng mặt nạ tốn khoảng 4 ms, nhỏ so với quét 768 chiều nên chưa phải chỗ nghẽn. Lọc theo khoảng số (năm ≥ 2021) chưa có: `where` chỉ so bằng.
- Dùng qua máy chủ: thêm `"selective": true` vào `/search` hoặc `/search/batch`. Không kết hợp được với `probes` hay `fast`.
