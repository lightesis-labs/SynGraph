# Vector lớn hơn bộ nhớ card: chuyển từng khối

Nguồn thô: `results/stream.json`. Mã: `GpuCompute._stream_scores` (`syngraph/compute.py`), `bench/stream_bench.py`, `tests/test_card_stream.py`.

## Cách hoạt động
- `GpuCompute(vector_bytes=None, vector_share=0.6, stream_bytes=128 MB)`: tổng vector nằm sẵn trên card tối đa `vector_bytes` (mặc định 60% bộ nhớ card còn trống lúc dùng lần đầu, đo bằng `cuMemGetInfo_v2`).
- Trường nào nạp vào làm vượt ngân sách thì **không nạp** mà chuyển từng khối 128 MB lên card, lật khối từ `[dòng, chiều]` sang `[chiều, dòng]` bằng một kernel ngay trên card (lật trên máy chủ mất 1,4 s mỗi lần tìm, trên card chỉ 0,16 s), tính điểm bằng **đúng kernel cũ**, kéo điểm của khối về. Nên điểm giống hệt từng bit với khi vector nằm sẵn trên card.
- Tìm chọn top-k, lọc theo ngưỡng, quét: dùng đường máy chủ trên điểm đã tính; đường chọn trên card (`CardTop`, `holders`) bỏ qua khi kho lớn quá. Thuật toán riêng (`run`) dùng `Field` quá lớn → báo lỗi rõ ràng, không im lặng sai.
- Trường đã nằm sẵn trên card không bị chuyển sang đường khối.

## Đo (500.000 × 384 chiều = 732 MB, ngân sách ép = 183 MB, RTX 4070, tìm top-10, trung vị 5 lần)
| Số câu hỏi | CPU (BLAS) | Card, nằm sẵn | Card, chuyển khối |
|---:|---:|---:|---:|
| 1 | 37,8 ms | 3,0 ms | 164,5 ms |
| 16 | 123,2 ms | 5,4 ms | 214,1 ms |

Kết quả chuyển khối **giống hệt từng bit** với nằm sẵn (`same_as_resident: true` cả hai dòng).

- Kết quả âm tính ghi lại: bản đầu lật khối trên máy chủ (NumPy) mất 1.460 ms (1 câu) vì chỉ ~0,5 GB/s; lật trên card đưa xuống 164 ms (9×).
- Vẫn chậm hơn CPU thuần ở 1 câu (4×) và 16 câu (1,7×): mỗi lượt tìm phải chép cả 732 MB qua PCIe. Lợi thế là **cùng bit** với card nằm sẵn (kho dùng card không lẫn hai cách làm tròn) chứ không phải tốc độ. Lượt nhiều câu hỏi chia đều chi phí chép; chưa đo lô lớn hơn 16.
- Ngân sách được ép nhỏ để mô phỏng kho lớn hơn card; chưa thử kho thật lớn hơn 12 GB.

## Chạy lại
`SYNBIT_PATH=<synbit> PYTHONPATH=. python bench/stream_bench.py 500000 --out results/stream.json`
