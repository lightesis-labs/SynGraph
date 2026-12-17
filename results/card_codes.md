# Vector không vừa card: bản nén int8 nằm sẵn trên card, kết quả vẫn giống hệt (2026-12-15)

Số thô: `results/card_codes.json`. Mã: `syngraph/card_codes.py`, dùng trong `GpuCompute.search` (`syngraph/compute.py`). Kiểm thử: `tests/test_card_codes.py`. Mã đo: `bench/card_codes_bench.py`.

## Vấn đề
Trước đây, khi một trường vector lớn hơn phần bộ nhớ card dành cho nó (60% bộ nhớ trống), mỗi lần tìm phải chép lại từng khối float32 lên card. Kết quả đúng nhưng chậm: ở 1 triệu vector 384 chiều (1,5 GB) mỗi câu mất khoảng 260 ms.

## Cách làm
1. Mỗi vector được nén thành 384 số nguyên 8 bit (1 byte mỗi chiều) cộng một hệ số `scale = max|v| / 127`, nhỏ đi khoảng 4 lần (1 triệu × 384: 1,5 GB còn 373 MB). Bản nén nằm sẵn trên card.
2. Với mỗi bản ghi, card tính một **chặn trên** của điểm thật: `điểm_nén × scale + |q| × sai_số_hàng + 1e-30`. `sai_số_hàng` được tính trước cho từng hàng sao cho điểm card tính bằng float32 (cộng lần lượt từng chiều, không gộp nhân-cộng) **không bao giờ** vượt chặn trên. Công thức (γ = d·u/(1−d·u), u = 2^-24):
   `sai_số_hàng = (|v − v̂| + 6γ(|v| + |v̂|)) × 1,001`, làm tròn lên. Độ dài `|q|` của câu hỏi tính bằng float64, nhân 1+1e-6 rồi làm tròn lên.
3. Lấy M bản ghi có chặn trên lớn nhất (dùng lại bộ chọn top-k trên card). Tính **điểm chính xác** cho M bản ghi đó trên máy chủ, theo đúng thứ tự phép cộng của card nên ra từng bit như card.
4. Dừng khi chặn trên của bản thứ M **nhỏ hẳn** điểm chính xác của bản thứ k (so sánh nhỏ hẳn nên điểm bằng nhau cũng an toàn). Chưa đủ thì nhân đôi M, tới 256. Vẫn chưa đủ thì câu đó quay về cách cũ (chép từng khối).
5. M bắt đầu bằng con số lần trước cần (nhớ theo trường và số kết quả). Việc này chỉ ảnh hưởng tốc độ, không đổi kết quả.

Vì mọi bản ghi bị loại đều có chặn trên thấp hơn điểm thật của bản thứ k, kết quả **giống hệt từng bit** cách cũ và cách để cả float32 trên card. Do đó cách này bật mặc định (`GpuCompute.compressed_search = True`); tắt đi chỉ để so sánh. Không cần công tắc "chấp nhận sai lệch".

Ghi, xóa bản ghi: hàng đổi được đánh dấu, lần tìm sau nén lại theo nhóm 4 hàng (4 byte gói vào một số 32 bit). Bản nén chiếm chỗ trong cùng ngân sách 60%; không đủ chỗ thì dùng cách cũ.

## Cách đo
- Chạy lại: `SYNBIT_PATH=H:/SynBit python bench/card_codes_bench.py --rows 1000000 --dim 384`.
- Dữ liệu giống embedding thật hơn: vector đơn vị quanh 2.000 tâm (độ tán 0,35), hạt giống 7; câu hỏi hạt giống 8. Lấy 10 kết quả, mỗi cỡ lô đo 5 lần, lấy số giữa.
- Máy: i5-13600K, RTX 4070 12 GB (driver 610.88; khoảng 5,4 GB đã bị chương trình khác dùng), Windows 11, Python 3.14.5, NumPy 2.5.5. Tải CPU khoảng 44% khi đo.
- Ba cách: chép từng khối (cũ), bản nén (mới), cả float32 nằm trên card (mốc trên, cần đủ bộ nhớ). Mã đo tự kiểm cả ba ra cùng kết quả.

## Kết quả: 1 triệu × 384 chiều

| Câu hỏi cùng lúc | Chép từng khối | Bản nén | float32 nằm sẵn | Số bản ghi tính lại / câu | Kết quả |
|---:|---:|---:|---:|---:|---|
| 1 | 262 ms | **8,0 ms** | 4,3 ms | 55 | giống hệt |
| 8 | 302 ms | **13,9 ms** | 4,9 ms | 54 | giống hệt |
| 64 | 808 ms | **101 ms** | 36,9 ms | 70 | giống hệt |

Bản nén nhanh hơn cách cũ 8–33 lần, chậm hơn để nguyên float32 khoảng 2–3 lần, chỉ tốn 1/4 bộ nhớ. Không câu nào phải quay về cách cũ.

Lần đo thử ở 200.000 × 128: một câu 20,1 → 2,1 ms (float32 nằm sẵn 0,9 ms); 64 câu 103 → 10 ms (5,0 ms).

## Điều học được
- Chặn trên phải bao cả sai số làm tròn của chính card (float32), không chỉ sai số nén. Đã kiểm bằng máy ở 1, 3, 40, 300 và 768 chiều: không lần nào điểm card vượt chặn trên.
- Chặn trên lỏng dần khi số chiều tăng: sai số so với điểm thật khoảng 7e-7 ở 1 chiều, tới 0,33 ở 768 chiều với dữ liệu ngẫu nhiên không cụm. Dữ liệu có cụm (như embedding thật) thì tách tốt hơn nên chỉ cần tính lại vài chục bản ghi.
- Phần tốn nhất bây giờ là bộ chọn top-k trên card: mỗi luồng giữ k mục bằng sắp xếp chèn, nên thời gian tăng nhanh theo k (200.000 × 128, một câu: k=10 khoảng 0,8–2 ms, k=40 khoảng 2,4–5,5 ms, k=256 khoảng 40–73 ms). Phần tính lại chính xác trên máy chủ thì nhỏ. Hướng sau: bộ chọn theo ngưỡng (radix select) cho k lớn.
- Phần nén dùng một kernel ghi riêng cho số nguyên 32 bit, để chắc chắn dãy bit được chép nguyên vẹn (không đi qua kernel ghi số thực).

## Giới hạn
- Chỉ dùng khi trường không vừa ngân sách card; vừa thì vẫn để nguyên float32.
- Chưa có chỉ mục gần đúng (IVF/HNSW) cho bản nén; vẫn quét hết, chỉ là quét 1 byte thay vì 4 byte mỗi chiều.
- Câu có bộ lọc chọn rất ít bản ghi vẫn đi đường lọc riêng như cũ.
