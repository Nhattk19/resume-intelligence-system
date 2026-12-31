# OCR, retrieval, and Qwen models

## Bundled OCR models

PaddlePaddle distributes both models under the [Apache License 2.0](LICENSE-2.0.txt). The inference files in `ocr/` are unmodified copies from the PaddleX cache, downloaded from the official BOS repository.

| Task | Model | Original archive |
| --- | --- | --- |
| Text detection | [PP-OCRv5_mobile_det](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det) | [Detection model (TAR)](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_mobile_det_infer.tar) |
| English text recognition | [en_PP-OCRv5_mobile_rec](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec) | [Recognition model (TAR)](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/en_PP-OCRv5_mobile_rec_infer.tar) |

CPU and GPU inference use the same weights. Keep `inference.json`, `inference.yml`, and `inference.pdiparams` in each model directory. Paths in the [configuration file](../configs/config.yaml) are relative to the project root. Paths in [checksums.json](checksums.json) are relative to the directory containing that file.

The system verifies SHA-256 checksums before the first OCR operation. If a file is missing or fails verification, restore the matching OCR files from the repository.

## Retrieval models downloaded on demand

| First use | Hugging Face repository | Revision |
| --- | --- | --- |
| Indexing or retrieval | [Xenova/bge-m3](https://huggingface.co/Xenova/bge-m3) | `4de13258` |
| Reranking retrieved passages | [onnx-community/bge-reranker-v2-m3-ONNX](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX) | `6f5ff652` |

The [downloader](../src/indexing/models.py) pins the full revision and SHA-256 checksum for each file. Each model includes `tokenizer.json` and `model_quantized.onnx`. Together, the models require about 1.17 GB. The first download requires access to Hugging Face and write permission for `models/rag/`.

With the GPU runtime installed, ONNX Runtime prefers CUDA and uses the CPU for operations that CUDA does not support. If CUDA is unavailable, the entire model runs on the CPU.

To download and verify both models in advance, run the following command from the project root.

```bash
python -m src.indexing.models
```

Later runs reuse the verified files. If a checksum fails, move the affected file out of the cache and run the command again. If the evaluation machine cannot access Hugging Face, download the models on another machine and copy the entire `models/rag/` directory. Git and Docker exclude this cache.

## Qwen for Experiment 1

Experiment 1 uses [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) with [Unsloth’s Q6_K GGUF weights](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q6_K.gguf). The first run downloads about 3.53 GB to `models/llm/Qwen3.5-4B-Q6_K.gguf` and verifies the SHA-256 checksum. To download the weights in advance, run `python -m src.chatbot.qwen_model`. The chatbot uses extracted text as its source of resume evidence.

On Windows x64, run `python -m src.chatbot.setup_llama` to download and verify the two [llama.cpp b9500 packages for CUDA 12.4](https://github.com/ggml-org/llama.cpp/releases/tag/b9500). On other platforms, install a version of `llama-server` that supports Qwen3.5 and add it to `PATH`. The server listens only on `127.0.0.1` and shuts down automatically when the process finishes. Git excludes both the runtime and the Qwen weights.

The [experiment configuration](../configs/experiment_qwen.yaml) used on an RTX 3060 Laptop GPU with 6 GB of VRAM processes one request at a time. It uses a 24,576-token context window, Flash Attention, and a Q8_0 key/value cache. The setting `enable_thinking: false` disables thinking for both routing and answer generation.

If Qwen fails, the chatbot does not switch to Gemini. If an input exceeds the context window, use a larger window on hardware with enough memory and document the change when comparing results.
