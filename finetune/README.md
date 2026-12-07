# Pipeline Fine-tune TTS Tiếng Việt Đa Giọng Đọc (`sea-g2p` + `pocket-tts` -> `xn-ptts`)

Thư mục này chứa trọn bộ công cụ tiền xử lý dữ liệu, cấu hình huấn luyện trên **Google Colab A100 (80GB VRAM)** và xuất checkpoint sang engine Rust `xn-ptts` cho tập dữ liệu **Tiếng Việt đa giọng đọc (~11GB audio)** kết hợp `pnnbao97/sea-g2p`.

## 1. Các thay đổi đã tích hợp sẵn trong mã nguồn `xn-ptts`

- **Tích hợp native `sea-g2p-rs` cho `--lang vi`** ([preprocess.rs](../ptts/src/preprocess.rs), [preprocess/sea_g2p.rs](../ptts/src/preprocess/sea_g2p.rs), [checkpoint.rs](../ptts/src/checkpoint.rs), [synth.rs](../ptts/src/synth.rs), [ptts-ffi/src/cpu.rs](../ptts-ffi/src/cpu.rs)): Hỗ trợ truyền trực tiếp văn bản Tiếng Việt + code-switching Tiếng Anh thô vào CLI/Server/Python/C-FFI với `--lang vi` (`lang="vi"`), tự động nạp từ điển nhị phân `sea_g2p.bin` đi kèm thư mục model mà không cần cài Python.
- **`TTSConfig.capitalize_first_letter`** ([tts_model.rs](../ptts/src/tts_model.rs), [plan.rs](../ptts/src/plan.rs), [synth.rs](../ptts/src/synth.rs), [ptts-wasm](../ptts-wasm/src/lib.rs), [coreml.rs](../ptts-ffi/src/coreml.rs)): Cho phép đặt `"capitalize_first_letter": false` trong `config.json` (và tự động tắt cho `--lang vi`) để giữ nguyên âm đầu IPA viết thường (`ɗ`, `ŋ`, `ɲ`, `ɣ`, `s`...) trên mọi đoạn văn bản dài và tự động đóng dấu chấm `.` kể cả khi âm tiết cuối kết thúc bằng dấu phụ kết hợp (`t̪`, `U+032A`) hoặc dấu trường âm (`ː`, `U+02D0`).
- **Ánh xạ khóa trọng số `pocket-tts` trực tiếp trong `loader::remap_key`** ([loader.rs](../ptts/src/loader.rs)): Tự động ánh xạ `flow_lm.bos_before_voice -> flow_lm.condition_provider.conditioners.speaker_wavs.sink` và `flow_lm.conditioner.proj.weight -> flow_lm.conditioner.output_proj.weight`.
- **Sửa kích thước KV cache của Voice Prompt có `prefix_sinks`** ([ptts-wasm/src/lib.rs](../ptts-wasm/src/lib.rs), [bench.rs](../ptts/examples/bench.rs)): Tính đủ token `bos_before_voice` qua `model.voice_prompt_len(...)`.

## 2. Cấu trúc thư mục `finetune/`

| File | Vai trò |
|---|---|
| [prepare_dataset.py](prepare_dataset.py) | Quét thư mục đa giọng đọc hoặc manifest `.jsonl/.csv/.tsv`, chạy `Normalizer(lang="vi").audit()` + `normalize_batch(punc_norm=True)`, lọc thời lượng `2.2s - 30.0s`, chuẩn hóa audio sang `24kHz mono WAV`, chia tập `train`/`valid` phân tầng theo từng speaker và chọn mẫu giọng chuẩn (`reference_voices.json`). |
| [apply_sea_g2p.py](apply_sea_g2p.py) | Chạy `G2P(lang="vi")` trên **toàn bộ câu** để bảo toàn ngữ cảnh Việt - Anh (`propagate_language`), hậu kiểm chất lượng CTC Alignment (lọc câu lệch transcript/thiếu biên, bù `+0.12s` đuôi âm tiết cuối Tiếng Việt) và ánh xạ chính xác từng từ vào `words`. |
| [train_vi_tokenizer.py](train_vi_tokenizer.py) | Huấn luyện SentencePiece Unigram gom **nguyên âm tiết IPA** (`split_by_unicode_script=False`, `split_by_number=False`, `split_digits=False`, `max_sentencepiece_length=16`, mật độ `~1.4 token/chữ`) và xuất `tokenizer.json` khớp 100% token IDs. |
| [train_vi_curriculum.py](train_vi_curriculum.py) | Bộ điều phối huấn luyện 3 pha chống lặp/mất chữ và chống overfit (Pha 1 Warmup bảng nhúng IPA -> Pha 2 Fine-tune `muon_lr=5e-4` tự lưu `best_valid_model.safetensors` -> Pha 3 Self-CFG Distillation nướng `CFG=1.5` vào thẳng model 6 lớp). |
| [configs/vi_pocket_24l.yaml](configs/vi_pocket_24l.yaml) | Cấu hình kiến trúc Teacher 24 lớp (`d_model=1024`, `capitalize_first_letter: false`). |
| [configs/vi_pocket_6l.yaml](configs/vi_pocket_6l.yaml) | Cấu hình kiến trúc Student 6 lớp tốc độ cao cho suy luận CPU/GPU/WASM. |
| [configs/finetune_vi_a100_teacher.yaml](configs/finetune_vi_a100_teacher.yaml) | Cấu hình Stage 1 trên A100 80GB (`batch_size: 64`, `reset_text_embedding: true`, `lr: 2e-4`, `precompute: true`, `compile: true`). |
| [configs/distill_vi_a100_student.yaml](configs/distill_vi_a100_student.yaml) | Cấu hình Stage 2 Depth + CFG Distillation (`24L -> 6L`, `distill_cfg_coef: 2.0`, `lr: 4e-4`). |
| [configs/finetune_vi_4h_1speaker.yaml](configs/finetune_vi_4h_1speaker.yaml) | Cấu hình fine-tune trực tiếp 1 giai đoạn (6 lớp, `vocab_size=1024`, `max_steps=8000`) cho tập 4 giờ, 1 giọng đọc trên Colab A100. |
| [export_to_xn_ptts.py](export_to_xn_ptts.py) | Xuất `model.safetensors`, sinh `config.json` khớp chính xác kích thước tensor, trích xuất toàn bộ giọng đọc `voices/<speaker>.safetensors` + `default-voice.safetensors` + `voices.jsonl` và tùy chọn lượng tử hóa `model.q8.gguf`. |
| [infer_vi.py](infer_vi.py) | Công cụ tổng hợp giọng nói Tiếng Việt trực tiếp từ văn bản thô (tự gọi `sea-g2p` + `xn-ptts` qua Python wheel hoặc binary CLI). |
| [colab_a100_vietnamese_tts.ipynb](colab_a100_vietnamese_tts.ipynb) | Notebook thực thi từng bước trên Google Colab A100 (80GB VRAM) cho tập đa giọng đọc lớn. |
| [colab_a100_giongnunhe_4h.ipynb](colab_a100_giongnunhe_4h.ipynb) | Notebook cấu hình sẵn cho bộ dữ liệu 4 giờ 1 giọng (`/content/drive/MyDrive/giongnunhe.zip`) trên Google Colab A100. |
| [kaggle_giongnunhe_4h.ipynb](kaggle_giongnunhe_4h.ipynb) | Notebook cấu hình sẵn cho Kaggle GPU (T4 x2 / P100 16GB) với `/kaggle/input/datasets/xkorenguyenthinh/giongnunhe/wavs` và `metadata.csv` 3 cột (`file.wav\|giongnunhe\|text`). |
| [colab_infer_vi.ipynb](colab_infer_vi.ipynb) | Notebook suy luận (inference) gọn nhẹ trên Colab CPU/GPU (tự cache wheel `ptts` lên Drive, hỗ trợ đọc câu lẻ, đọc file `.txt` dài và clone giọng từ WAV). |
| [run_colab_a100.sh](run_colab_a100.sh) | Script chạy tự động từng bước hoặc toàn tuyến trên Colab / máy chủ Linux A100. |

## 3. Quy trình chạy nhanh trên Google Colab A100 (80GB VRAM)

1. Mở `https://huggingface.co/kyutai/pocket-tts`, chấp nhận điều khoản `CC-BY-4.0` và chuẩn bị Hugging Face Access Token (**bắt buộc dùng repo `kyutai/pocket-tts`**, không dùng `pocket-tts-without-voice-cloning`).
2. Mở notebook [colab_a100_vietnamese_tts.ipynb](colab_a100_vietnamese_tts.ipynb) trên Google Colab (chọn Runtime -> **A100 GPU**), trỏ `DATASET_INPUT` tới bộ dữ liệu ~11GB audio đa giọng đọc và chạy tuần tự từ Cell 1 đến Cell 9.
3. Hoặc chạy qua dòng lệnh trên máy Linux / Colab terminal:
   ```bash
   DATASET_INPUT=/content/raw_vi_11gb \
   WORK_DIR=/content/drive/MyDrive/vi_xn_ptts_work \
   bash finetune/run_colab_a100.sh all
   ```

## 4. Sử dụng mô hình sau khi xuất trên `xn-ptts`

```powershell
# Cách 1: Chạy trực tiếp bằng binary Rust thuần với native `sea-g2p-rs` (`--lang vi`, không cần Python)
cargo run --release -p ptts --bin ptts --features cli -- --model ./my_vi_model --lang vi --voice speaker_01 "Xin chào Việt Nam! Hôm nay là ngày 04/12/2026." -o out.wav

# Cách 2: Gọi trực tiếp từ wheel Python `ptts` với `lang="vi"` hoặc qua wrapper `finetune.infer_vi`
python -m finetune.infer_vi --model ./my_vi_model --voice speaker_01 "Xin chào Việt Nam! Hôm nay là ngày 04/12/2026." -o out.wav

# Clone giọng mới trực tiếp từ mẫu WAV 3-10 giây
python -m finetune.infer_vi --model ./my_vi_model --voice ./sample_ref.wav "Anh gửi 500k vào tài khoản VietinBank lúc 9h30 nhé." -o cloned.wav
```
