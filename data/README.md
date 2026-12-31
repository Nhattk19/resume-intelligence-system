# Dữ liệu CV và hỏi đáp về ứng viên

Bộ đánh giá gồm **30 CV tiếng Anh, 45 trang và 35 câu hỏi**. Mỗi vị trí Backend Engineer, Full Stack Engineer và Software Engineer có 5 Junior và 5 Mid. Trong 18 người có 2 năm kinh nghiệm, mỗi cấp bậc có 9 người. Hai nhóm còn lại gồm 6 Junior có 1 năm và 6 Mid có 3 năm kinh nghiệm.

## Dùng dữ liệu

- Lấy đầu vào từ [data/raw/](raw/). Mỗi mã ứng viên tương ứng với một hồ sơ trong [ie_gold.json](../labels/ie_gold.json). Mỗi hồ sơ tuân theo [resume.schema.json](../resume.schema.json).
- Dùng [questions.jsonl](questions.jsonl) làm đầu vào chatbot và [mô tả công việc của vị trí Kỹ sư phần mềm](../job_description.md) làm ngữ cảnh cho các câu hỏi về vị trí tuyển dụng.
- Qdrant lưu vector của các đoạn văn theo trang CV. `catalog.json` lưu văn bản trang và dữ liệu IE. Hệ thống đọc JD khi cần đối chiếu công việc ở bước `job_matching`. Các lệnh `extract`, `index` và `ask` không đọc đáp án trong [labels/](../labels/).

### Thư mục được tạo khi chạy

| Đường dẫn trong `data/` | Nội dung |
| --- | --- |
| `processed/` | Văn bản, thứ tự đọc, tọa độ và phương pháp trích xuất của từng trang khi chạy `process` hoặc sử dụng `extract --processed-dir data/processed`. |
| `extracted/` | Một JSON cho mỗi CV theo schema, kể cả khi CV có nhiều ảnh. |
| `.extracted.sources/` | Bản ghi nguồn, mã kiểm tra và văn bản trang do `extract` tạo bên cạnh thư mục đầu ra để `index` tra lại bằng chứng. |
| `index/` | Chỉ mục Qdrant Local và `catalog.json` cho `ask`. Khi chỉ mục chính thiếu hoặc không khớp, `eval` tạo hoặc dùng lại chỉ mục trong `evaluation/` theo nội dung CV và cấu hình xử lý. |

Git bỏ qua bốn đường dẫn trên. Để dựng lại từ bản tải mới, chạy [các lệnh trong README](../README.md) từ gốc dự án. Giữ `raw/` và `questions.jsonl` trong bản nộp. Khi chuyển thư mục JSON sang máy khác, cần mang theo thư mục nguồn tương ứng hoặc lập chỉ mục trực tiếp từ CV gốc.

### Phân bố định dạng

| Đầu vào | CV một trang | CV hai trang | Số CV | Số tệp | Số trang |
| --- | ---: | ---: | ---: | ---: | ---: |
| PDF văn bản | 5 | 5 | 10 | 10 | 15 |
| PDF mô phỏng bản quét | 4 | 6 | 10 | 10 | 16 |
| JPG | 1 | 4 | 5 | 9 | 9 |
| PNG | 5 | 0 | 5 | 5 | 5 |
| **Tổng** | **15** | **15** | **30** | **34** | **45** |

### Tên tệp và cách ghép trang JPG

Tên tệp dùng họ tên ứng viên, thay khoảng trắng bằng dấu gạch dưới. Ví dụ, [Maya_Chen.pdf](raw/Maya_Chen.pdf) có mã hồ sơ là `Maya_Chen` trong nhãn IE và trích dẫn QA.

Tách hậu tố `_p1` hoặc `_p2` khỏi tên ảnh để lấy mã hồ sơ. Ví dụ, [trang 1](raw/Kai_Nguyen_p1.jpg) và [trang 2](raw/Kai_Nguyen_p2.jpg) của Kai Nguyen cùng thuộc `Kai_Nguyen`. Sắp xếp ảnh theo số trang rồi trích xuất thành **một JSON cho mỗi ứng viên**. Với ảnh đơn, mã là tên tệp bỏ phần mở rộng và trang là 1. Với PDF, dùng số trang trong tài liệu, bắt đầu từ 1.

## Nguồn và quy ước gán nhãn

Từ tập [BrainResearchGroup/candidate-matching-synthetic](https://huggingface.co/datasets/BrainResearchGroup/candidate-matching-synthetic) theo giấy phép MIT, lọc được 865 hồ sơ tiếng Anh thuộc ba vị trí và hai cấp bậc trên. Chọn 30 hồ sơ có từ 1 đến 3 năm kinh nghiệm để tạo các tình huống so sánh giữa những ứng viên có thâm niên gần nhau.

Giữ chức danh, cấp bậc, ngành, số năm kinh nghiệm, trình độ học vấn và kỹ năng gốc. Bổ sung thông tin liên hệ, học vấn chi tiết, kỹ năng, dự án và chứng chỉ tùy hồ sơ. Viết lại kinh nghiệm theo từng ứng viên. Tên, thông tin liên hệ, trường học, công ty, dự án, chứng chỉ và số liệu về hiệu quả công việc đều là dữ liệu giả lập.

Bộ dữ liệu dùng 8 mẫu, gồm 15 CV một cột và 15 CV hai cột, có các biến thể thiết kế đồ họa. PDF quét được mô phỏng ở ba mức chất lượng.

- Mỗi CV có họ tên chỉ gồm chữ cái tiếng Anh và khoảng trắng, cùng ít nhất một cách liên hệ. Có 3 CV thiếu email (`"email": null`), 3 CV thiếu số điện thoại (`"phone": null`) và 3 CV thiếu mục dự án (`"projects": []`). Hoạt động mô tả trong kinh nghiệm làm việc thuộc `experience`.
- Với công việc có đủ mốc thời gian, `start_date` và `end_date` dùng định dạng `YYYY-MM`. Khi tính thời lượng, tính cả tháng đầu và tháng cuối. Chỉ kiểm tra chồng lấn giữa các công việc có đủ mốc thời gian.
- Trong 6 kỳ thực tập, 3 kỳ chỉ ghi thời lượng. Ví dụ, với “Software Engineering Intern / 5 months”, nhãn ghi `"start_date": null, "end_date": null, "duration_months": 5`. Hai mốc tháng chưa xác định. Chỉ điền `duration_months` khi CV nêu rõ thời lượng. Với bộ dữ liệu này, cộng số tháng thực tập đó một lần vào tổng kinh nghiệm.
- Trường `skills` giữ cách viết trong danh sách kỹ năng trên CV, kể cả các biến thể như Postgres và PostgreSQL. Chỉ đưa công nghệ trong mô tả công việc hoặc dự án vào trường này khi có trong danh sách kỹ năng.
- Trường `certifications` là danh sách rỗng nếu CV thiếu chứng chỉ.
- Nhãn IE được tạo từ cùng dữ liệu dùng để dựng CV. Các bước kiểm tra có hỗ trợ của AI gồm kiểm tra cấu trúc JSON, đối chiếu văn bản PDF, so sánh điểm ảnh với bản dựng và kiểm tra trích dẫn theo trang. Tôi đã rà soát thủ công toàn bộ nhãn của 30 CV và 35 câu hỏi.

## Hỏi đáp

[QA gold](../labels/qa_gold.jsonl) có 30 câu trả lời được, 69 đoạn trích từ 30 ứng viên và 5 câu thiếu thông tin. Mỗi dòng trong `questions.jsonl` chỉ chứa `id` và `question`. Nhãn bổ sung đáp án, khả năng trả lời và nguồn tham chiếu. Câu hỏi, đáp án và [mô tả công việc (JD)](../job_description.md) gốc đều được viết bằng tiếng Anh. Tôi tạm dịch JD sang tiếng Việt để tiện đọc, sau đó chuyển lại sang tiếng Anh cho bản nộp.

Khi chấm độ chính xác trích dẫn, cặp `(resume_id, page)` phải thuộc tập trang tham chiếu của câu hỏi và `quote` phải xuất hiện nguyên văn trong văn bản trang đã đọc, kể cả khoảng trắng. Judge chấm riêng mức độ hỗ trợ cho câu trả lời. Phiếu kiểm chứng được tạo cục bộ khi đánh giá QA. Xem [kết quả rà soát 12 mẫu mỗi cấu hình](../REPORT.md#judge-validation).

| Câu | Nội dung |
| --- | --- |
| Q01–Q05 | Tra cứu thông tin trực tiếp |
| Q06–Q10 | Suy luận trên một CV |
| Q11–Q14 | Tổng hợp bằng chứng ở hai trang của một CV |
| Q15–Q20 | So sánh nhiều ứng viên |
| Q21–Q24 | Phân biệt kỹ năng liệt kê với ví dụ đã triển khai |
| Q25–Q30 | So sánh ứng viên theo nhiệm vụ và yêu cầu trong JD |
| Q31–Q35 | Thiếu dữ kiện, kỳ vọng `answerable=false` và `citations=[]` |

