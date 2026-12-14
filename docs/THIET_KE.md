# Thiết kế: dữ liệu lớn, chạy trên Mac, đủ chắc để dùng thật (2026-12-12)

Ghi trước khi viết mã. Bản CPU float32 trong RAM vẫn là chuẩn đúng; đường mới nào cũng phải có test so với nó.

```mermaid
flowchart TD
  S["Máy chủ HTTP"] --> D["DurableStore: nhật ký + bản chụp"]
  D --> E["EdgeStore: bảng cạnh"]
  E --> V["Vector: RAM hoặc tệp trên đĩa"]
  E --> C["Tính điểm: CPU / nén int8 / CUDA / MLX"]
  E --> I["Dựng gần đúng theo cụm (tùy chọn)"]
```

## 1. Dữ liệu lớn
- **Vector trên đĩa:** mỗi trường một tệp float32, ánh xạ vào bộ nhớ (memmap).
- **Nén int8 để quét:** mỗi vector một hệ số, lưu kèm sai số thật `||v - v̂||`. Vì `|q·v - q·v̂| <= ||q||·sai số`, ứng viên là mọi dòng có `điểm gần đúng + cận sai số >= ngưỡng`; chỉ các dòng này được tính lại từ float32. Kết quả từ ngưỡng trở lên là chính xác, nên bảng cạnh không đổi.
- **Dựng bảng gần đúng (IVF):** chia cụm, mỗi câu hỏi chỉ quét `probes` cụm gần nhất. **Không chính xác**, chỉ bật khi người dùng yêu cầu; `probes = số cụm` thì phải trùng bản chính xác.

## 2. Chạy trên Mac
- Synbit Vulkan bắt buộc `shaderRoundingModeRTEFloat32`; MoltenVK trên Apple M3 Max báo `false` (https://vulkan.gpuinfo.org/displayreport.php?id=32536), nên Synbit từ chối máy Mac. Không nới đảm bảo của Synbit.
- Dùng MLX (thư viện mảng của Apple) sau cùng một giao diện tính điểm. MLX có bản cho Windows nên kiểm được mã ở đây (chạy CPU); **tốc độ trên chip Apple chưa đo được**.

## 3. Đủ chắc để dùng thật
- **Nhật ký ghi trước:** ghi và ép xuống đĩa rồi mới sửa trong bộ nhớ. Mỗi bản ghi có số thứ tự và mã kiểm lỗi.
- **Bản chụp:** ghi tệp tạm, ép đĩa, đổi tên; sau đó mới cắt nhật ký. Chết giữa hai bước thì số thứ tự giúp không chạy lại lần hai.
- **Không ghi đè dòng mà bản chụp đang dùng:** sửa bản ghi thì viết sang dòng mới; dòng cũ chỉ được dùng lại sau bản chụp kế tiếp. Nhờ vậy bản chụp không cần chép cả vector.
- **Máy chủ:** thư viện chuẩn Python, mặc định chỉ nghe trên máy này; muốn mở ra mạng thì bắt buộc có mã truy cập (biến môi trường).

## Trường hợp biên phải có test
| Loại | Trường hợp | Cách xử lý |
|---|---|---|
| Rỗng | kho rỗng; trường vector bị thiếu; dựng từ 0 bản ghi | trả danh sách rỗng |
| Sai | vector sai độ dài/NaN; khóa chứa ký tự NUL; xóa khóa không có; JSON hỏng; thân quá lớn | báo lỗi, không ghi gì |
| Đồng thời | nhiều yêu cầu cùng lúc; hai tiến trình mở cùng thư mục | một khóa trong tiến trình; khóa tệp giữa tiến trình |
| Sập giữa chừng | tiến trình bị giết khi đang ghi; đuôi nhật ký dở dang; sập giữa bản chụp và cắt nhật ký | mọi thao tác đã trả lời xong phải còn |
| Hỏng tệp | mã kiểm lỗi sai ở giữa nhật ký; tệp vector bị cụt | dừng và báo lỗi, không tự bỏ dữ liệu |
| Dữ liệu cũ | tệp `EdgeStore.save` phiên bản 1 | vẫn mở được (có tệp mẫu trong `tests/data/`) |
| Cấu hình đổi | mở thư mục với ngưỡng/K/số chiều khác | từ chối, yêu cầu dựng lại |

## Điều thay đổi hoặc phát hiện khi viết mã
- **Hợp đồng tính điểm:** `scores(..., floor)`: mục từ `floor` trở lên phải chính xác, mục dưới chỉ cần nhỏ hơn `floor`. Nhờ vậy bản nén bỏ qua được gần hết float32.
- **Card NVIDIA gắn với luồng:** gọi Synbit CUDA từ luồng khác luồng tạo ra nó báo `CUDA error 201: invalid device context`. `GpuCompute` gắn lại ngữ cảnh ở mỗi lần gọi; máy chủ còn dồn mọi việc với kho vào một luồng riêng (MLX trên chip Apple chưa kiểm được chuyện này).
- **Không ghi đè dòng cũ:** khi thử tắt tính chất này, các bài "tắt đột ngột rồi mở lại" **vẫn đạt** vì chạy lại nhật ký tự sửa dần. Giữ lại vì nó cho phép nói chắc: chạy lại nhật ký thấy đúng vector như lần đầu, và bản chụp đứng một mình vẫn đúng. Bài `test_later_writes_never_touch_what_the_snapshot_uses` giữ tính chất này.
- **Giới hạn thời gian mở lại:** mỗi thao tác trong nhật ký phải chạy lại (một lần thêm bản ghi), nên tự chụp theo cả dung lượng (256 MB) lẫn số thao tác (mặc định 2000).
- **Windows hạ tốc độ tiến trình (bẫy lớn nhất khi đo):** trên i5-13600K (lõi mạnh + lõi tiết kiệm), tiến trình không có cửa sổ bị dồn sang nhân tiết kiệm điện sau vài giây, nên phép quét 20.000 vector từ 3 ms thành 6-12 ms, một phép cộng đơn giản từ 7 ms thành 40-50 ms. `syngraph.system.prefer_performance()` xin Windows đừng hạ; máy chủ và bộ đo tự gọi. Hệ điều hành khác không làm gì.
- **Quá nhiều luồng tính toán làm chậm:** thư viện nhân ma trận mặc định dùng cả 20 luồng, một vài luồng rơi vào nhân yếu và cả nhóm phải chờ. Dựng bảng gần đúng 20.000 bản ghi: 20 luồng 102 s, 12 luồng 8 s, 6 luồng 7 s, 1 luồng 9 s. Đặt `OPENBLAS_NUM_THREADS` bằng số nhân mạnh (6 trên máy này) trước khi chạy. Mac M-series cũng có nhân mạnh/yếu nhưng chưa đo.
- **Bản nén chậm hơn, không nhanh hơn:** giải nén int8 sang float32 mỗi lần quét tốn thời gian hơn phép nhân. Đã thử nhân hệ số sau phép nhân ma trận thay vì trước (1 câu hỏi: 65 -> 34 ms) nhưng vẫn chậm ~4 lần (256 câu) tới 11 lần (1 câu) so với float32. Giá trị của bản nén là RAM (1/4), không phải tốc độ.
- **Tệp vector cụt:** `np.memmap` chế độ `r+` sẽ lặng lẽ lấp số 0 nếu tệp ngắn hơn yêu cầu, nên phải kiểm kích thước trước khi ánh xạ.

## Chưa làm trong đợt này
Mã hóa đường truyền (đặt sau cổng HTTPS), bảng cạnh trên đĩa (bảng vẫn nằm trong RAM, khoảng 0,5 KB mỗi bản ghi). Phân quyền và máy dự phòng đã thêm ở đợt 2026-12-14, xem mục dưới.

## Phân quyền và máy dự phòng (2026-12-14)
- **Phân quyền** (server/access.py): mỗi mã một vai và tuỳ chọn phạm vi theo thuộc tính. Kiểm quyền và làm việc nằm trong **cùng một lượt** trên luồng của kho, nên yêu cầu khác không chen được giữa lúc kiểm và lúc ghi/đọc. Lọc duyệt áp lên cả nút trung gian, nên đường đi không lộ khoá ngoài phạm vi.
- **Sao chép** (server/replica.py, `DurableStore.changes`/`apply_changes`): máy chính giữ trong RAM các bản ghi nhật ký gần nhất; máy dự phòng hỏi "sau vị trí (số thứ tự, giá trị nối chuỗi) có gì". Máy dự phòng ghi nhật ký của nó trước rồi mới áp, dùng đúng đường chạy lại khi phục hồi sau sự cố, nên không có đường ghi thứ hai phải giữ cho khớp. Để giống từng bit, nhật ký ghi cả lô thành một bản ghi và kèm số dòng của từng bản ghi (xem docs/PAPER_NOTES.md).
- **Bản đầu** đi bằng đúng `backup()`, chép vào thư mục tạm, mở thử (cấu hình phải khớp) rồi mới đổi tên. Chép dở không để lại kho dùng được.
- **Chủ ý không tự động:** không tự nâng máy, không tự tải lại, không xoá dữ liệu.

## Giới hạn đã biết của việc phát hiện hỏng (do người kiểm tra độc lập tìm ra, 2026-12-13)
- **Tệp vector:** (đã khắc phục 2026-12-14) mỗi dòng vector nay có CRC32 lưu trong bản chụp, đổi một bit là báo lỗi. Kho tạo trước đó chưa có mã kiểm cho đến bản chụp kế tiếp.
- **Đuôi nhật ký:** bản ghi cuối cùng có mã kiểm tra sai bị coi là ghi dở và bỏ đi (có ghi cảnh báo vào log), vì không thể phân biệt ghi dở với hỏng đúng ở bản ghi cuối. Hệ quả: nếu đĩa làm hỏng đúng thao tác cuối cùng thì thao tác đó mất, dù đã báo thành công. Hỏng ở giữa nhật ký thì báo lỗi, không bỏ.
- Tệp bản chụp hoặc `meta.json` hỏng nay báo `CorruptStore`, không còn lỗi thô của thư viện.
- Máy chủ: kiểm token trước khi đọc thân; đọc thân quá giờ trả 408 và đóng; Content-Length không hợp lệ đóng kết nối (tránh lẫn yêu cầu kế tiếp).
