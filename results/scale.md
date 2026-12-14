# Dữ liệu lớn: bản nén, dựng bảng gần đúng, kho trên đĩa

Nguồn số liệu thô: `results/scale.json`. Chạy lại: `OPENBLAS_NUM_THREADS=6 python bench/scale_bench.py` (khoảng 15 phút).

## Cách đo
- i5-13600K (6 nhân mạnh + 8 nhân yếu, 20 luồng), Windows 11 10.0.26300, Python 3.14.5, NumPy 2.5.5, ổ đĩa của máy dev. Không dùng card (đường chính xác ở đây là CPU để so cho công bằng).
- Dữ liệu nhân tạo từ `bench/synthetic.py`, 1024 chiều, seed 7, K=16, ngưỡng 0,7, 4 quan hệ. `noise` là độ nhiễu quanh tâm nhóm: 0,5 = nhóm rõ, 0,65 = nhóm mờ hơn.
- Có 2 điều kiện phải đặt, nếu không số đo sai nhiều lần (xem docs/THIET_KE.md): `OPENBLAS_NUM_THREADS=6` và xin Windows không hạ tốc độ (`syngraph.system.prefer_performance`, bộ đo tự gọi).
- Máy còn chạy việc của các phiên khác nên mỗi số có thể lệch vài chục phần trăm. Chưa lặp nhiều lần để lấy khoảng tin cậy.

## Bản nén int8 (256 câu hỏi quét toàn bộ)
| Số bản ghi | float32 | int8 | Bộ nhớ mỗi vector | Mất kết quả |
|---|---|---|---|---|
| 20.000 | 29 ms | 110 ms | 4096 B -> 1032 B | 0 |
| 100.000 | 157 ms | 601 ms | 4096 B -> 1032 B | 0 |

Điểm của các mục từ ngưỡng trở lên lệch tối đa 4,8e-7 so với float32 (đúng chuẩn). **Bản nén chậm hơn 3,8-3,9 lần**, chỉ có lợi khi RAM là giới hạn. Ở 1 câu hỏi chậm ~11 lần (giải nén cả khối cho một câu).

## Dựng bảng: chính xác (CPU) so với gần đúng (IVF, `probes` = số cụm quét)
Recall cạnh = tỷ lệ cạnh của bản chính xác mà bản gần đúng có; "trùng duyệt" = tỷ lệ 200 lần duyệt cho đúng cùng kết quả.

| n | noise | Cách | Thời gian | Recall cạnh | Trùng duyệt |
|---|---|---|---|---|---|
| 20.000 | 0,5 | chính xác | 10,1 s | 1 | 1 |
| 20.000 | 0,5 | probes 4 / 8 / 16 / 32 | 5,8 / 6,5 / 7,8 / 11,6 s | 0,981 / 0,990 / 0,996 / 0,999 | 0,983 / 0,993 / 0,999 / 0,999 |
| 20.000 | 0,65 | chính xác | 9,4 s | 1 | 1 |
| 20.000 | 0,65 | probes 4 / 8 / 16 / 32 | 5,5 / 6,2 / 7,4 / 12,2 s | 0,955 / 0,974 / 0,987 / 0,996 | 0,957 / 0,963 / 0,991 / 0,996 |
| 100.000 | 0,5 | chính xác | 212 s | 1 | 1 |
| 100.000 | 0,5 | probes 4 / 8 / 16 / 32 | 59 / 62 / 68 / 86 s | 0,881 / 0,928 / 0,964 / 0,987 | 0,915 / 0,927 / 0,965 / 0,991 |
| 100.000 | 0,65 | chính xác | 207 s | 1 | 1 |
| 100.000 | 0,65 | probes 4 / 8 / 16 / 32 | 57 / 62 / 69 / 86 s | 0,792 / 0,856 / 0,913 / 0,958 | 0,780 / 0,865 / 0,907 / 0,969 |

Đọc kết quả: ở 100.000 bản gần đúng nhanh 2,5-3,6 lần nhưng sót 7-14% cạnh với probes=8; muốn sót dưới 5% phải probes=32 (nhanh 2,4 lần). Ở 20.000 lợi chỉ 1,5-1,8 lần. Tức là IVF **chưa đủ tốt** để thay bản chính xác khi cần kết quả đầy đủ; nên dùng khi chấp nhận thiếu cạnh, hoặc khi có card để dựng chính xác (xem results/gpu.md).

## Kho trên đĩa (DurableStore, nạp bằng IVF probes 8)
| n | Nạp | Thêm 1 bản ghi (có ghi nhật ký) | Duyệt 1 hạt giống | Chụp | Mở lại + chạy lại 100 thao tác | Đĩa |
|---|---|---|---|---|---|---|
| 20.000 | 6,9 s | 16,7 ms | 0,08 ms | 0,09 s | 1,6 s | 0,51 GB |
| 100.000 | 60,9 s | 79,8 ms | 0,09 ms | 0,28 s | 7,2 s | 2,51 GB |

Thêm 1 bản ghi tốn thời gian chủ yếu ở phép quét toàn bộ (tuyến tính theo n). Cùng máy, trong RAM thuần thêm 1 bản ghi ở 20.000 là 14-16 ms: nhật ký + đĩa thêm ~1-4 ms.

## Lần đo đầu bị sai và nguyên nhân (kết quả âm)
Lần đo đầu cho nạp 20.000 trên đĩa 156 s, thêm 1 bản ghi 68 ms, bản nén chậm 4,3 lần. Không phải do đĩa: bản trong RAM cũng 199 s. Hai nguyên nhân (chi tiết trong docs/THIET_KE.md): (1) dùng cả 20 luồng nhân ma trận (102 s so với 7 s khi dùng 6 luồng), (2) Windows dồn tiến trình sang nhân tiết kiệm điện (phép quét 3 ms thành 6-12 ms).
