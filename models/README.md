# Mô hình OCR, RAG và Qwen

## OCR đi kèm dự án

PaddlePaddle phát hành hai model dưới [giấy phép Apache 2.0](LICENSE-2.0.txt). Các tệp suy luận dưới `ocr/` được sao chép nguyên bản từ cache PaddleX sau khi tải từ kho BOS chính thức.

| Chức năng | Thông tin model | Gói gốc |
| --- | --- | --- |
| Xác định vùng chữ | [PP-OCRv5_mobile_det](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det) | [BOS tar](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_mobile_det_infer.tar) |
| Đọc chữ tiếng Anh | [en_PP-OCRv5_mobile_rec](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec) | [BOS tar](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/en_PP-OCRv5_mobile_rec_infer.tar) |

CPU và GPU dùng chung trọng số. Giữ cả ba tệp `inference.json`, `inference.yml` và `inference.pdiparams` trong từng thư mục. [Cấu hình](../configs/config.yaml) xác định đường dẫn từ thư mục gốc dự án. Các đường dẫn trong [checksums.json](checksums.json) tính từ thư mục chứa tệp checksum.

Chương trình kiểm tra SHA-256 trước lần OCR đầu tiên. Nếu thiếu tệp hoặc mã kiểm tra sai, khôi phục đúng phiên bản OCR từ kho mã nguồn.

## RAG tải theo nhu cầu

| Lần sử dụng đầu tiên | Kho trên Hugging Face | Phiên bản |
| --- | --- | --- |
| Lập chỉ mục hoặc truy xuất | [Xenova/bge-m3](https://huggingface.co/Xenova/bge-m3) | `4de13258` |
| Xếp hạng lại khi truy xuất | [onnx-community/bge-reranker-v2-m3-ONNX](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX) | `6f5ff652` |

[Trình tải](../src/indexing/models.py) cố định mã phiên bản đầy đủ và SHA-256 của từng tệp. Mỗi mô hình gồm `tokenizer.json` và `model_quantized.onnx`. Với bộ GPU, ONNX Runtime ưu tiên CUDA và dùng CPU cho các phép tính chưa hỗ trợ trên GPU. Nếu CUDA không khả dụng, toàn bộ mô hình chạy trên CPU. Tổng dung lượng tải khoảng 1,17 GB. Cần kết nối Hugging Face và quyền ghi vào `models/rag/` khi chưa có tệp.

Để tải trước và kiểm tra cả hai mô hình, chạy `python -m src.indexing.models` từ gốc dự án. Các lần sau dùng lại tệp đã xác minh. Nếu có lỗi checksum, chuyển tệp báo lỗi ra khỏi thư mục cache rồi chạy lại lệnh. Nếu máy chấm không truy cập được Hugging Face, có thể tải trước ở máy khác và sao chép nguyên thư mục `models/rag/`. Git và Docker bỏ qua cache này.

## Qwen cho thí nghiệm 1

[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) dùng [bản GGUF Q6_K của Unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q6_K.gguf). Lần chạy đầu tự tải khoảng 3,53 GB vào `models/llm/Qwen3.5-4B-Q6_K.gguf` và kiểm tra SHA-256. Có thể tải trước bằng `python -m src.chatbot.qwen_model`. Chatbot chỉ dùng văn bản đã trích xuất từ CV.

Trên Windows x64, `python -m src.chatbot.setup_llama` tải và xác minh hai gói [llama.cpp b9500 cho CUDA 12.4](https://github.com/ggml-org/llama.cpp/releases/tag/b9500). Máy khác cần có `llama-server` hỗ trợ Qwen3.5 trong PATH. Tiến trình chỉ lắng nghe trên `127.0.0.1` và tự đóng khi hoàn tất. Git bỏ qua cả runtime và trọng số Qwen.

Cấu hình thử nghiệm trên RTX 3060 Laptop 6 GB dùng một luồng yêu cầu, cửa sổ 24.576 token, Flash Attention và bộ nhớ đệm K/V Q8_0. Tắt thinking bằng `enable_thinking: false` cho cả phân loại và sinh câu trả lời. Không tự chuyển sang Gemini khi Qwen lỗi. Nếu đầu vào vượt cửa sổ, cần tăng dung lượng ngữ cảnh trên phần cứng phù hợp và ghi nhận thay đổi khi so sánh.
