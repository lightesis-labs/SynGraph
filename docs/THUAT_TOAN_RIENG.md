# Thuật toán riêng chạy thẳng trên card (2026-12-13)

Mục tiêu: người dùng (ví dụ một ứng dụng suy luận) tự viết thuật toán của mình bằng ngôn ngữ kernel của SynBit, rồi chạy ngay trên **vector và trạng thái đang nằm sẵn trên card** của kho, không phải kéo dữ liệu về. Cùng một mã chạy được trên CPU để làm bản đối chiếu.

```mermaid
flowchart TD
    A["Algorithm: biên dịch kernel một lần"] --> B["store.run(algorithm, threads, scalars, arrays)"]
    B --> C["Gắn mảng: Field / Live / State / mảng NumPy"]
    C --> D{"compute"}
    D -->|"GpuCompute"| E["Chạy trên card, dùng bản sao vector có sẵn"]
    D -->|"CpuCompute"| F["Chạy bằng bộ chạy CPU của SynBit (bản đối chiếu)"]
    E --> G["Trả giá trị mỗi luồng; chép lại mảng đã ghi"]
    F --> G
```

## Hợp đồng

- `Algorithm(source)`: biên dịch và kiểm kernel một lần (lỗi cú pháp/kiểu báo ngay, kèm số dòng của SynBit). Biết mảng nào bị ghi.
- Mảng truyền vào theo đúng thứ tự tham số mảng của kernel. Mỗi mảng là một trong:
  - `Field("tên")`: vector của một trường, **chỉ đọc**. Bố cục cố định cho mọi đường tính: phần tử `i` của dòng `t` nằm ở `i * stride + t` (stride = sức chứa hiện tại). Truyền `Dim()`, `Rows()`, `Stride("tên")` vào danh sách tham số: kho thay bằng giá trị hiện tại ngay lúc chạy, đúng cả khi kho vừa mở rộng. Kernel ghi vào mảng này bị từ chối trước khi chạy (nếu không, bản sao trên card lệch khỏi kho).
  - `Live()`: i32/u32, 1 nếu dòng đang sống, độ dài = sức chứa. Chỉ đọc.
  - `State`: bộ nhớ **nóng** tạo bằng `store.hot_state(kiểu, n)`, nằm lại trên card giữa các lần gọi (điểm kích hoạt, tín hiệu suy giảm theo thời gian, bộ đếm va chạm...). Đọc/ghi từ ngoài bằng `read()` / `write()`. Không lưu xuống đĩa: mở lại kho thì tạo lại.
  - mảng NumPy 1 chiều đúng kiểu (`float32`, `int32`, `uint32`): chép lên, nếu kernel ghi thì chép lại tại chỗ khi thành công.
- Kết quả: mảng giá trị trả về của mỗi luồng (kiểu theo khai báo của kernel), hoặc `None` nếu kernel không trả gì.
- Kho cần `GpuCompute` hoặc `CpuCompute`; `CompressedCompute`/`MlxCompute` báo `NotImplementedError` rõ ràng.

## Trường hợp biên và cách xử lý

| Loại | Trường hợp | Xử lý |
|---|---|---|
| Rỗng | 0 luồng; kho rỗng; mảng NumPy rỗng | không chạy / chạy với độ dài 0; không lỗi cấp phát |
| Sai đầu vào | thiếu/thừa mảng hay tham số; sai kiểu NumPy (không tự ép); mảng 2 chiều; trường lạ; `Field` mà kernel ghi vào; mảng NumPy chỉ đọc bị ghi; cùng một mảng gắn hai lần; `State` của compute khác hoặc đã giải phóng; luồng âm | `ValueError`/`TypeError` trước khi chạm card; không đổi gì |
| Lỗi khi chạy | chỉ số vượt biên, hết ngân sách vòng lặp | ném `AlgorithmFault` (cùng loại trên CPU và card); **mảng NumPy của người gọi không bị đổi**; `State` có thể đã ghi dở (ghi rõ trong tài liệu) |
| Đồng thời | gọi từ nhiều luồng | `DurableStore` giữ khóa; `EdgeStore` như các thao tác khác, người gọi tự khóa |
| Bộ nhớ nóng đồng thời | đọc/ghi/giải phóng `State` của `DurableStore` khi kernel ở luồng khác đang chạy | `State` dùng chung khóa của kho nên đợi kernel xong (trước đây CPU đọc thấy giá trị giữa chừng) |
| Dữ liệu cũ | kho đã lưu từ trước | không đổi định dạng tệp; `State` không lưu đĩa |
| Sửa dữ liệu | ghi/xóa bản ghi trước khi chạy | bản sao trên card được đồng bộ (`changed()`) trước khi chạy |
| Hết bộ nhớ card | cấp phát vùng đệm tạm thất bại (ví dụ số luồng rất lớn) | báo lỗi và **compute dùng tiếp được**: vùng đệm cũ được bỏ khỏi bảng trước khi giải phóng. Trước đây con trỏ đã trả vẫn nằm trong bảng, lần chạy sau báo "illegal memory access" và `GpuCompute` mới cũng hỏng |
| Nhiều kho dùng chung một compute | kho khác sửa dòng khi bản sao đang giữ mảng của kho này | chỉ ghi nhớ dòng đã sửa nếu mảng đó đang được sao; kho còn lại chép lại cả mảng ở lần chạy sau (trước đây `IndexError`) |
| Nhiều `DurableStore` dùng chung compute | mở/đóng kho thứ hai, nạp lại kho | chỉ bỏ bản sao (`drop_mirrors`), không giải phóng `State` của kho khác. Compute do người dùng đưa vào thì người dùng tự đóng; `State` của một kho tự giải phóng khi kho đóng |
| Mảng NumPy chỉ đọc | kernel chỉ đọc mảng `writeable=False` | chạy được trên cả CPU và card (CPU trước đây lỗi khi chép ngược) |
| Nhiều thuật toán | tạo hàng trăm `Algorithm` khác nhau | card giữ tối đa `max_runners` (mặc định 32) bộ chạy, bỏ bộ ít dùng nhất (trước đây giữ mãi, tăng không giới hạn) |
| Số luồng / tham số số | `np.int64(3)` làm số luồng; `1.5`, `None`, chuỗi, `True`, số ngoài khoảng cho `i32`/`u32`/`f32` | số nguyên NumPy được nhận (trước đây card lỗi `ArgumentError`); số luồng tối đa 2³¹−1; tham số sai kiểu bị `TypeError`, ngoài khoảng bị `ValueError` (trước đây `1.5`→1, `2**40`→0, `None`→NaN lặng lẽ) |
| Hai kho (hai luồng) dùng chung một card | `DurableStore` A và B cùng một `GpuCompute`, chạy/tìm kiếm cùng lúc | khóa nằm ở compute (`compute.lock`), mọi kho dùng nó xếp hàng chung; trước đây mỗi kho một khóa riêng nên hai luồng chạy chen trên cùng bộ đệm card và ra `CUDA error 700`. `State`, đóng compute, bỏ bản sao cũng dùng khóa này, nên kho này đọc/giải phóng `State` an toàn khi kho kia đang chạy kernel trên nó |

## Giới hạn đã biết (chưa sửa ở đây)
- Các kho dùng chung một compute chạy **lần lượt**, không song song (một card, một bộ đệm). Muốn song song thì mỗi kho một compute.
- Trước đây `Runner.close` của SynBit không gỡ module khỏi card (3300 lượt tốn thêm +135 MB). SynBit đã sửa: gỡ module, 3000 lượt chỉ +1 MB (có kiểm thử `tests/test_runner_close.py` bên SynBit). synGraph dùng bản SynBit đã sửa khi `SYNBIT_PATH` trỏ tới đó.
- Bài `test_rows_are_reused_after_checkpoint` từng lỗi một lần (`PermissionError` ở đổi tên tệp trên Windows) rồi qua ở lần chạy lại; chưa tìm nguyên nhân (có thể do trình quét tệp hoặc phiên khác đang dùng đĩa).
- Bit của **NaN** có thể khác giữa CPU và card (dấu/payload, ví dụ `0.0/0.0`: CPU `ffc00000`, card `7fffffff`). Đo bằng phép toán thô của SynBit: 78 từ lệch trên 196 cặp × 6 phép, cả 78 đều là NaN. Giá trị hữu hạn và vô cực giống từng bit. Nguyên nhân nằm ở bộ chạy của SynBit (dự án riêng), không nằm ở synGraph. SynBit đã nhận lỗi nhưng **chưa sửa**: hướng là chuẩn hoá NaN về `7fffffff` ở đường CPU, cần đo thêm các phép neg/abs/min/max và đọc/ghi. Trong lúc đó synGraph không so bit của NaN; kernel không nên so bit của NaN.
- Mảng NumPy truyền vào được chép lên rồi chép lại, không ánh xạ trực tiếp; `EdgeStore` không tự khóa (người gọi khóa hoặc dùng `DurableStore`).

## Kiểm tra
`tests/test_algorithm.py`: so CPU với card (cùng mã) trên điểm tích trong, trạng thái nhiều lượt gọi, ghi mảng NumPy, và mọi dòng bảng trên. Kernel phải có kết quả giống từng bit giữa hai đường.
