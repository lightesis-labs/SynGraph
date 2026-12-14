# Bảng cạnh tính sẵn so với quét sống (chạy lại trong dự án này, 2026-12-12)

Mã đo: `bench/chain_bench.py` -> `results/chain_edges.json`. Dữ liệu nhân tạo 20.000 bản ghi × 3 vector 1024 chiều, 200 câu hỏi, seed 7. "Quét sống" là NumPy trên CPU, không phải Milvus thật.

| K lưu | Phạm vi thấy | Quét sống (ms/câu) | Đọc bảng (ms/câu) | Phép phải quét dự phòng | Cùng tập kết quả |
|---:|---:|---:|---:|---:|---:|
| 8 | 100% | 113 | 0,20 | 0% | 200/200 |
| 8 | 50% | 113 | 20,9 | 15,0% | 200/200 |
| 8 | 10% | 140 | 55,5 | 42,4% | 200/200 |
| 16 | 100% | 125 | 0,23 | 0% | 200/200 |
| 16 | 50% | 116 | 0,21 | 0% | 200/200 |
| 16 | 10% | 127 | 0,73 | 0,38% | 200/200 |
| 32 | 100% | 166 | 0,29 | 0% | 200/200 |
| 32 | 50% | 138 | 0,25 | 0% | 200/200 |
| 32 | 10% | 126 | 0,20 | 0% | 200/200 |

Dựng bảng trên CPU: 13-17 giây. Số đo gần với lần đầu trong dự án Synbit; chênh nhỏ do máy đang chạy việc khác.
