# Card đồ họa (CUDA qua Synbit) so với CPU (2026-12-12)

Mã đo: `bench/gpu_bench.py` -> `results/gpu.json`. Dữ liệu nhân tạo 1024 chiều, seed 7, K=16, 3 trường vector, 4 quan hệ.
Máy: RTX 4070 (driver 610.88), i5-13600K, Windows 11, Python 3.14.5, NumPy 2.5.5. Lúc đo card đang dùng chung (4,6 GB đã chiếm, tải 12%).

Chạy lại: đặt `SYNBIT_PATH` là thư mục chứa gói `synbit`, rồi `python bench/gpu_bench.py`.

## Dựng bảng và thêm bản ghi (mỗi lượt đo dựng một lần; thêm lấy trung vị 30 lần)

| Số bản ghi | Dựng CPU | Dựng card | Thêm 1 bản ghi CPU | Thêm trên card |
|---:|---:|---:|---:|---:|
| 20.000 | 21,7 s | 18,3 s (1,2 lần) | 21,3 ms | 5,8 ms (3,7 lần) |
| 100.000 | 372 s | 200 s (1,9 lần) | 79,2 ms | 9,2 ms (8,6 lần) |

Bảng điểm giữa hai đường lệch tối đa 2,1e-6 (do làm tròn).

## Tính điểm cho 512 câu hỏi (trung vị 5 lần)

`width` là số câu hỏi mỗi luồng card xử lý trong một lần đọc vector.

| Số bản ghi | CPU | width=1 | 4 | 8 | 16 |
|---:|---:|---:|---:|---:|---:|
| 20.000 | 146 ms | 220 ms | 90 ms | 70 ms | 72 ms |
| 100.000 | 752 ms | 1.562 ms | 348 ms | 186 ms | 146 ms |

## Điều rút ra
- **Kết quả âm:** mỗi luồng chỉ lo một câu hỏi thì card chậm hơn CPU. Phải gộp nhiều câu hỏi vào một lần đọc vector.
- Dựng bảng chỉ nhanh hơn 1,2-1,9 lần dù tính điểm nhanh hơn 2-5 lần. Phần chọn K láng giềng vẫn chạy trên CPU từng dòng (`set_list`); chưa đo tách riêng nó chiếm bao nhiêu.
- Lượt dựng và thêm dùng width=8 (mặc định); ở 100.000 bản ghi width=16 tính điểm nhanh hơn, chưa đo lại lượt dựng với giá trị đó.

## Giới hạn
Một máy, một card đang dùng chung, dữ liệu nhân tạo. Chưa so với Milvus, FAISS hay cuVS.
