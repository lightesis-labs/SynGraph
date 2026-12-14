# Thuật toán riêng chạy trên card (2026-12-13)

Đo: `bench/algorithm_bench.py` — mỗi bước gồm 2 kernel do người dùng viết: (1) điểm tích trong giữa một câu hỏi và mọi vector của một trường, (2) cập nhật trạng thái kích hoạt có suy giảm `act = act*0.9 + điểm` trên các dòng sống; trạng thái nằm lại trên card giữa các lần gọi. Chiều 256, hạt giống 7, 15 lần đo sau 1 lần chạy nóng, i5-13600K + RTX 4070 (driver 610.88), `OPENBLAS_NUM_THREADS=6`, `SYNBIT_PATH` trỏ tới SynBit. Thời gian không tính nạp vector lần đầu lên card. Kết quả hai đường **giống từng bit** (`same_as_cpu: true` ở mọi dòng).

Lệnh: `OPENBLAS_NUM_THREADS=6 SYNBIT_PATH=... python bench/algorithm_bench.py <số bản ghi> 256`.

| Số bản ghi | CPU (bộ chạy CPU của SynBit) | Card, trung vị | Card, nhỏ nhất–lớn nhất |
|---|---|---|---|
| 20.000 | 152 ms | 0,20 ms | 0,19–0,25 ms |
| 200.000 | 1.608–2.228 ms | 1,1 ms (một lần đo khác: 7,8 ms) | 1,0–9,7 ms |
| 500.000 | 4.163 ms | 2,6 ms | 2,3–52,9 ms |
| 1.000.000 | 7.963 ms | 5,6 ms | 4,5–7,4 ms |

## Đọc kết quả
- Cột CPU là **bản đối chiếu** (bộ chạy của SynBit, một luồng), không phải CPU tối ưu; đừng đọc "nhanh hơn 1.400 lần" như so với NumPy. Nó có để chứng minh cùng một kernel cho cùng kết quả từng bit.
- Số trên card dao động mạnh giữa các lần chạy (card dùng chung với các phiên làm việc khác trong lúc đo; có lần 200k đo 17 ms, có lần 1 ms). Chỉ nên tin cỡ độ lớn, không tin từng con số.
- Dữ liệu nạp thẳng vào kho (bỏ qua dựng bảng cạnh) để chỉ đo thuật toán; ở 1.000.000 bản ghi tiến trình dùng khoảng 7 GB RAM.
- Chưa đo: so với NumPy tối ưu cùng phép tính, kernel nhiều bước (đi đồ thị trên card), va chạm nhiều luồng suy nghĩ.
