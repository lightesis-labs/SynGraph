# Ghi theo lô

## Kế hoạch và hợp đồng trước khi triển khai (2026-12-13)

```mermaid
flowchart TD
    A["Kiểm tra toàn lô"] --> B["Ghi nhật ký, ép đĩa một lần"]
    B --> C["Ghi vector mới"]
    C --> D["Sửa cạnh bị ảnh hưởng theo khối"]
    D --> E["Trả thành công"]
```

- Thêm `upsert_many(records)` cho kho RAM, kho bền và HTTP. Lô chứa các cặp khóa/vector; mỗi khóa xuất hiện một lần. Trùng khóa trong lô bị từ chối để thứ tự sửa không mơ hồ.
- Kiểm tra và sao chép toàn bộ đầu vào trước khi sửa dữ liệu hay nhật ký. Lô rỗng không ghi gì; sai kích thước, NaN, khóa sai, trường lạ hay bộ sinh lỗi phải giữ nguyên kho.
- Đánh dấu các dòng sửa là hết hiệu lực cùng lúc; giữ dòng cũ của bản chụp trên đĩa. Dựng lại hàng mới và hàng đầy từng chứa dòng sửa; hàng còn lại chỉ gộp ứng viên mới. Tính theo khối qua giao diện CPU/GPU sẵn có, không dựng lại toàn đồ thị.
- Cả lô là một bản ghi nhật ký (kèm số dòng của từng bản ghi), một lần ép đĩa: chết trước trả lời thì lô còn đủ hoặc mất cả. Khi đã trả thành công phải phục hồi đủ lô. Có thể gửi lại cùng khóa/vector. (Đổi ngày 2026-12-14; trước đó mỗi bản ghi một khung PUT và có thể còn một phần đầu lô. Đổi để chạy lại nhật ký giống từng bit, xem PAPER_NOTES.md.)
- Kho bền khóa cả lô: người đọc và người ghi khác không thấy trạng thái giữa lô. Kho RAM vẫn cần người gọi tự khóa. Lỗi sau khi bắt đầu ghi khiến kho bền ngừng phục vụ cho đến khi mở lại.
- Kiểm tra: so bản CPU dựng lại, thêm/sửa/xóa xen kẽ, tái sử dụng dòng, vector thiếu, quan hệ cùng trường/không đối xứng, bằng điểm, ngưỡng thấp, khối nhỏ; dữ liệu cũ vẫn mở và ghi lô được. Thử lỗi ghi/tính, đuôi nhật ký đứt, phục hồi và nhiều luồng. Đo ghi lẻ và ghi lô trên cùng dữ liệu, ghi rõ phần nào được tính thời gian.

Đây là phần ghi theo lô của P1; đoạn bất biến, chuyển lõi sang Rust và các mục tiêu một triệu bản ghi vẫn là công việc riêng.
