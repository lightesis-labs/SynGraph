# Câu chậm khi nhiều người dùng cùng lúc: đo, tìm nguyên nhân, sửa (2026-12-15)

Trang này trả lời ba câu hỏi: khi nhiều người gọi máy chủ cùng lúc, **những câu chậm nhất chậm vì đâu**, cách đo có đáng tin không, và đã sửa được gì.

## Cách đo

- **Bộ đo:** `bench/concurrency_bench.py`. Máy chủ chạy trong một tiến trình riêng. Người gọi được chia ra nhiều tiến trình, mỗi người một luồng và một kết nối giữ nguyên. Mỗi mức đo trong 5 giây.
- **Dữ liệu:** 20.000 bản ghi, mỗi bản ghi có 2 vector 384 chiều nhân tạo (seed 0) và một đoạn văn bản.
- **Văn bản giống thật hơn:** từ được rút theo luật Zipf (mũ 1,3) từ kho 50.000 từ, nên có vài từ rất phổ biến và nhiều từ hiếm, giống văn bản thật.
  - Mỗi văn bản dài 30 từ (seed 1).
  - Mỗi câu hỏi dài 4 từ.
- **Loại việc:**
  - `search`: tìm theo vector.
  - `hybrid`: tìm lai, tức vector và từ khóa cùng lúc.
  - `hybrid_mixed`: 90% tìm lai và 10% sửa lẻ một bản ghi.
  - `mixed`: 90% duyệt đồ thị và 10% sửa lẻ.
- **Máy chủ tự báo thời gian.** Mỗi câu trả lời có thêm dòng đầu `Server-Timing`, cho biết câu đó tốn bao lâu ở mỗi chặng:
  - xếp hàng chờ luồng kho;
  - tính;
  - tổng thời gian trong máy chủ;
  - số câu được tính chung một lượt.
- **Bộ đo tách 1% câu chậm nhất (đọc và ghi riêng) thành năm phần:**
  - gửi trễ: ở vòng mở, người gọi còn bận câu trước nên gửi câu này muộn hơn lịch;
  - xếp hàng (với lệnh ghi: chờ luồng ghi);
  - tính (với lệnh ghi: ép đĩa và áp vào kho của cả nhóm);
  - phần còn lại trong máy chủ (đọc JSON, mã hóa kết quả);
  - phần ngoài máy chủ (mạng, và luồng bên gọi chờ tới lượt chạy).
- **Vòng kín và vòng mở.**
  - **Vòng kín (mặc định):** mỗi người gửi câu mới ngay khi câu trước xong. Cách này **che bớt thời gian xếp hàng**: khi máy chủ chậm, người gọi tự gửi chậm lại (lỗi đo gọi là "coordinated omission").
  - **Vòng mở (`--rate R`):** câu hỏi đến ngẫu nhiên theo phân bố Poisson, tổng cộng R câu mỗi giây. Độ trễ được tính từ lúc lẽ ra câu phải được gửi.
- **Máy:** Windows 11 10.0.26300, i5-13600K (20 luồng), RTX 4070 12 GB (driver 610.88), Python 3.14.5, NumPy 2.5.5.
  - Máy dùng chung với phiên khác. Trước khi đo đã kiểm tra tải: CPU 15–17%, card rảnh.
  - Mỗi ô chỉ đo một lần. So hai lần đo cùng một việc không đổi (`mixed`), số liệu lệch tới khoảng 15%. Chỉ nên tin những thay đổi lớn hơn mức đó.
- **Chạy lại:**

  ```
  python bench/concurrency_bench.py --compute cuda --workloads search hybrid hybrid_mixed mixed --out results/tail_cuda_after.json
  ```

  Bỏ `--compute cuda` để đo trên CPU. Dữ liệu thô nằm ở `results/tail_{cuda,cpu}.json` (trước khi sửa) và `results/tail_{cuda,cpu}_after.json` (sau khi sửa).

## Phát hiện 1: lệnh ghi bị "bỏ đói" khi nhiều người tìm lai

Trước khi sửa, với 64 người gọi `hybrid_mixed`, nửa số lệnh ghi phải chờ **0,75 giây trên card** và **0,98 giây trên CPU**. Trong khi đó, cũng 10% ghi nhưng đi cùng việc duyệt đồ thị (`mixed`) thì lệnh ghi chỉ chờ 70–80 ms.

**Tìm nguyên nhân.**
- Đo trong cùng tiến trình: một lệnh ghi lẻ chỉ mất 2 ms trên card và 5 ms trên CPU. Có văn bản hay không cũng gần như nhau. Nhóm 64 lệnh ghi mất 2 lượt 50 ms trên card và 6 lượt trên CPU. Vậy bản thân việc ghi **không nặng**.
- Nguyên nhân nằm ở hàng đợi. Máy chủ có một luồng kho chạy lần lượt từng việc:
  - Trước đây, **mỗi câu tìm thêm một việc vào hàng**, dù chỉ việc đầu tiên thực sự trả lời cả đợt.
  - Mỗi lượt ghi (tối đa 50 ms) phải xếp sau tất cả các việc đó.
  - Trong lúc chờ, câu tìm mới liên tục đến, nên nhiều việc phía trước lại có việc thật để làm.
  - Một nhóm ghi cần vài lượt, mỗi lượt lại xếp hàng từ đầu.

**Sửa.**
- Mỗi đợt câu tìm chỉ chiếm **một chỗ** trong hàng của luồng kho. Câu tìm đến sau đi chung đợt đang chờ.
- Nếu đợt vượt quá giới hạn 256 câu, phần còn lại được xếp xuống **cuối hàng**, tức là sau các lượt ghi đang chờ.
- Như vậy một lượt ghi chờ tối đa khoảng một đợt tìm.
- Cách gom và kết quả từng câu không đổi: câu nào cũng vẫn được tính như cũ.
- Mã nằm ở `server/app.py` (`_queued`, `_answer_searches`). Kiểm thử là `tests/test_grouping.py::test_waiting_searches_take_one_place_in_the_store_queue`: 5 câu đang chờ chỉ chiếm 1 chỗ, và phần vượt giới hạn vẫn được trả lời.

**Kết quả** với 64 người gọi, đo một lần mỗi phía:

| Máy | Việc | Yêu cầu/giây | Ghi p50 / p99 (ms) | Đọc p50 / p99 (ms) |
|---|---|---|---|---|
| card | hybrid_mixed | 812 → **1235** | 746 / 1154 → **132 / 190** | 12,1 / 59,6 → 35,9 / 87,9 |
| card | hybrid_mixed (16 người) | 707 → **1201** | 130 / 299 → **33 / 43** | 8,8 / 22,5 → 10,5 / 19,3 |
| CPU | hybrid_mixed | 574 → **736** | 977 / 1402 → **221 / 303** | 19,5 / 113 → 66,8 / 137 |
| CPU | hybrid_mixed (16 người) | 463 → **629** | 192 / 383 → **59 / 89** | 13,2 / 44,8 → 19,6 / 41,2 |

- Lệnh ghi nhanh hơn **4,4–5,7 lần**, và tổng số yêu cầu mỗi giây tăng 27–70%.
- Độ trễ đọc ở 64 người tăng lên vì trước đây phần lớn người gọi bị kẹt ở lệnh ghi, nên số câu đọc ít hơn. Nay họ được phục vụ, hàng chờ đọc dài hơn. Đây là đổi chác công bằng: ghi không còn phải chịu thiệt.
- Ở `search` và `hybrid` không có ghi, số yêu cầu mỗi giây cũng tăng: card 2802 → 3094 và 1384 → 1512; CPU 842 → 1204 và 760 → 899. Có lẽ vì luồng kho không phải chạy hàng chục việc rỗng nữa. Mức tăng trên card nằm trong vùng nhiễu (khoảng 10%), còn mức tăng trên CPU thì vượt nhiễu.
- `mixed` (duyệt đồ thị) không đi qua đường gom nên không đổi. Mọi chênh lệch ở đó là nhiễu.

## Phát hiện 2: 64 người tìm trên CPU tốn một nửa thời gian ở ngoài máy chủ

Trong 1% câu chậm nhất (`search`, CPU, 64 người), trước khi sửa: 167 ms gồm 81 ms xếp hàng, 2 ms tính và **84 ms ngoài máy chủ**. Sau khi sửa: 105 ms gồm 60 ms xếp hàng và 43 ms ngoài máy chủ.

Phần "ngoài máy chủ" là thời gian các luồng (của máy chủ và của bên gọi trên cùng máy) chờ tới lượt chạy. Python chỉ cho một luồng chạy mã Python tại một thời điểm. Vì vậy **số này là giới hạn của cách đo trên một máy**, không phải chi phí người dùng thật phải chịu khi gọi qua mạng.

## Phát hiện 3: việc duyệt đồ thị chậm vì xếp sau lệnh ghi

Trong `mixed`, 1% câu đọc chậm nhất gần như toàn là thời gian xếp hàng. Ví dụ trên card với 64 người: 56 trong 77 ms, còn phần tính chỉ 0,09 ms. Câu duyệt rất nhẹ nhưng phải chờ sau các lượt ghi tối đa 50 ms (`APPLY_SLICE`).

Đây là đánh đổi đã chọn từ trước: ghi theo lượt ngắn để người đọc không phải chờ cả nhóm ghi. Lượt ngắn hơn sẽ giảm thời gian chờ đọc nhưng tốn thêm lần chuyển qua lại. Chưa đổi.

## Phát hiện 4 (không tái hiện): câu tìm lai lẻ thỉnh thoảng chậm trên card

Lần đo đầu, với một người gọi `hybrid` trên card, nửa số câu tính xong trong 2 ms nhưng 1% chậm nhất trung bình 15,5 ms.

Đã kiểm tra ba khả năng:
- **Lần chạy đầu chậm:** không phải. Trong cùng tiến trình, 40 câu đầu đều 2–9 ms.
- **Python dọn bộ nhớ:** không phải. Trong một lần đo, việc dọn toàn bộ (thế hệ 2) chỉ xảy ra 1 lần, khoảng 18 ms. Thử "đóng băng" bộ nhớ sau khi nạp (`gc.freeze`) cũng cho cùng kết quả.
- **Đo lại máy chủ:** 1% chậm nhất chỉ còn 4,6 ms, cả khi bật lẫn khi tắt dọn bộ nhớ.

Kết luận: lần đầu nhiều khả năng bị phiên khác dùng card cùng lúc. Lúc kiểm tra trước khi đo lại, card đang bận 68% vì một tiến trình khác. Không sửa gì.

## Phát hiện 5: vòng mở — câu đọc chậm vì xếp sau lệnh ghi của chính người đó

**Lần đo đầu cho số sai.** Card, `hybrid_mixed`, 64 người, vòng mở. Ở 600 câu/giây (khoảng nửa sức), 1% câu đọc chậm nhất tới 1 giây, và gần hết thời gian đó nằm "ngoài máy chủ". Có hai lỗi:
- **Bộ đo chưa tách "gửi trễ".** Mỗi người gọi gửi lần lượt trên một kết nối. Nếu một câu chậm, các câu xếp lịch sau nó phải đợi, và thời gian đợi đó bị tính nhầm là "ngoài máy chủ". Nay bộ đo ghi riêng lúc gửi thật so với lịch (cột "gửi trễ").
- **Lệnh ghi chưa báo thời gian.** Máy chủ trước đây chỉ báo `Server-Timing` cho câu tìm. Nay lệnh ghi lẻ cũng báo: thời gian chờ luồng ghi, thời gian ghi cả nhóm, và cỡ nhóm. Kiểm thử là `tests/test_grouping.py::test_single_writes_report_their_wait_and_group_in_server_timing`.
- **Lý do chính: card đang bị phiên khác dùng (52% bận lúc kiểm tra).** Đo lại khi card rảnh (2%), số liệu trở lại bình thường. Từ nay, trước mỗi lần đo phải xem card có bận không.

**Đo lại khi máy rảnh** (CPU 23%, card 2%). Mỗi mức đo một lần, 5 giây. Dữ liệu ở `results/tail_open_cuda.json`.

| Mức đến (câu/giây) | Đạt được | Đọc p50 / p99 (ms) | Ghi p50 / p99 (ms) | 1% đọc chậm nhất: gửi trễ / xếp hàng / tính (ms) | 1% ghi chậm nhất: chờ / ghi (ms) |
|---:|---:|---|---|---|---|
| 600 | 608 | 6,2 / 74 | 12,7 / 104 | 31 / 19 / 22 | 26 / 84 |
| 1000 | 1023 | 10,7 / 114 | 28,9 / 196 | 156 / 9 / 10 | 143 / 34 |
| 1150 | 1175 | 18,4 / 272 | 48,9 / 347 | 295 / 10 / 13 | 78 / 46 |

- Câu đọc trong máy chủ luôn nhanh: xếp hàng cộng tính chỉ 20–40 ms, kể cả ở 1150 câu/giây.
- Phần lớn đuôi chậm của câu đọc là **gửi trễ**. Người gọi phải đợi lệnh ghi trước đó của chính mình xong. Với người dùng thật gửi lần lượt trên một kết nối, đây là độ trễ có thật. Nếu họ mở nhiều kết nối thì câu đọc không phải chờ.
- Lệnh ghi chậm chủ yếu vì **chờ nhóm ghi trước** (mỗi lần chỉ ép đĩa một nhóm). Ép đĩa thường mất 2,2 ms (p99 4,3 ms), nhưng hiếm khi có lần lên tới 300 ms. Đây là ổ đĩa Windows, không phải mã.
- Gần 1235 câu/giây (sức tối đa đo ở vòng kín), đuôi chậm tăng nhanh. Đó là dấu hiệu máy chủ gần đầy, đúng như lý thuyết hàng đợi.
- Chạy lại:

  ```
  python bench/concurrency_bench.py --compute cuda --workloads hybrid_mixed --clients 64 --rate 600 1000 1150 --out results/tail_open_cuda.json
  ```

## Giới hạn

- Mỗi ô chỉ đo một lần, không xen kẽ trước/sau nhiều vòng như `results/concurrency.md`.
- Bên gọi và máy chủ chạy trên cùng một máy.
- Dữ liệu là nhân tạo. Văn bản theo luật Zipf giống thật hơn văn bản đều, nhưng vẫn không phải văn bản thật.
- Vòng mở vẫn gửi lần lượt trên một kết nối mỗi người. Bộ đo tách được phần "gửi trễ" ra, nhưng chưa mô phỏng người dùng mở nhiều kết nối song song.
