# Kế hoạch ba mục (2026-12-14)

Nguyên tắc chung: kết quả mặc định không đổi (kho không khai báo quan hệ, không bật tuỳ chọn thì
ra giống hệt trước); dữ liệu cũ mở được; mọi thay đổi ghi nhật ký trước khi báo thành công.

## 1. Quan hệ do người dùng khai báo, đường đi, lấy lại bản ghi

- Liên kết có hướng `(nguồn, đích, kiểu, trọng số 0 < w ≤ 1)`, gắn theo khoá (không theo số dòng).
- Duyệt: liên kết được đi cùng cạnh "giống nhau"; tuỳ chọn theo câu hỏi: độ sâu, độ mạnh tối
  thiểu, chọn quan hệ / kiểu liên kết, chiều, trả đường đi.
- Liệt kê khoá theo trang, lấy lại vector và thuộc tính của một bản ghi.

Trường hợp biên: bản ghi không tồn tại; tự nối với mình; trọng số 0 / âm / >1 / NaN / đúng-sai;
kiểu rỗng hoặc quá dài; nối lại (thay trọng số); gỡ liên kết không có; xoá bản ghi thì mất liên
kết hai chiều; sửa bản ghi thì giữ liên kết; một mục hỏng trong lô thì không ghi gì; độ sâu 0;
không chọn quan hệ nào; bản ghi bị lọc không được xuất hiện kể cả ở giữa đường đi; bản chụp và
nhật ký cũ; mất điện sau khi nối; sao lưu có liên kết.

## 2. Quy mô lớn

- Chỉ mục tìm gần đúng theo cụm (dùng lại `ivf.py`), chỉ bật khi câu hỏi yêu cầu; không lưu
  xuống đĩa; mặc định vẫn quét chính xác.
- Đo ở 1 triệu vector thật (Cohere 768 chiều).

Trường hợp biên: kho rỗng; trường không có vector nào; bản ghi thêm / sửa / xoá sau khi dựng chỉ
mục; bộ lọc hẹp (quét chính xác phần được lọc); hỏi gần đúng khi chưa dựng chỉ mục; số cụm quét
lớn hơn số cụm.

## 3. Phân quyền, máy dự phòng

- Nhiều mã truy cập, mỗi mã một vai (đọc / ghi / quản trị) và tuỳ chọn phạm vi theo thuộc tính,
  do máy chủ ép, người gọi không nới được.
- Máy dự phòng: tải một bản sao từ máy chính rồi kéo thay đổi định kỳ; chỉ đọc; chuyển thành máy
  chính bằng một lệnh. Sao chép không đồng bộ (mất máy chính có thể mất vài giây ghi cuối).

Trường hợp biên: thiếu / sai mã; sai vai; người bị giới hạn phạm vi đọc, ghi đè, chuyển bản ghi
ra ngoài phạm vi; lô có một mục ngoài phạm vi; cấu hình sai thì không khởi động; máy chính tắt;
máy dự phòng tụt quá xa (dừng và báo); máy chính khôi phục từ bản sao cũ (dừng, không tự ghi đè);
máy đã chuyển thành chính không được quay lại làm dự phòng trên cùng dữ liệu; tải dở.

## Thay đổi so với kế hoạch khi viết mã

- **Tụt quá xa thì không tự tải lại.** Nếu máy chính từng được khôi phục từ bản cũ, "tải lại tự
  động" sẽ xoá đúng phần dữ liệu mà máy dự phòng đang giữ hộ. Máy dự phòng dừng kéo, báo `behind`
  hoặc `diverged`; người vận hành làm trống thư mục rồi khởi động lại nếu muốn chép lại.
- **Nhận ra lệch lịch sử bằng giá trị nối chuỗi** (CRC32 cộng dồn của mọi thao tác, mỗi kho khởi đầu
  bằng một số ngẫu nhiên, lưu trong bản chụp) thay cho một tệp "mã lịch sử" riêng: bắt được cả
  trường hợp hai bên cùng số thứ tự nhưng khác nội dung.
