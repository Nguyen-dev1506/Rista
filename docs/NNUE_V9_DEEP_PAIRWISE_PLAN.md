# Rista NNUE V9 — Deep Pairwise Architecture Plan

> **Branch:** `feat/nnue-v9` (tách từ `main` `7f0eff9` — `Rista 8.0`)  
> **Mục tiêu:** Đột phá sức mạnh đánh giá vị trí (`+15` đến `+35` Elo kỳ vọng) bằng mạng sâu có tương tác cặp (Pairwise Multiplication) và đa lớp phi tuyến (`L1 -> L2 -> L3`), thay thế mạng phẳng `v5` (`768 -> 8 SCReLU`) đã bão hòa trên dữ liệu cũ.  
> **Ràng buộc phần cứng mục tiêu:** Laptop `Intel Core i5-1245U` (`12 MB` L3 Cache, AVX2, không GPU rời) để chạy engine thực chiến; `Google Colab A100 80 GB VRAM` để train bằng `jw1912/bullet` (Rust CUDA).

---

## 1. Tại sao chuyển từ `v5` sang `V9` Deep Pairwise?

1. **Giới hạn của mạng phẳng `v5`:**
   - `v5` dùng `(768*8 -> 768)x2 -> 8` SCReLU (chỉ có 1 lớp ẩn tuyến tính sau Feature Transformer).
   - Thiếu khả năng mô hình hóa **tương tác giữa các quân/tọa độ** ở mức sâu (ví dụ: phối hợp Xe-Mã tấn công cánh vua, cấu trúc tốt đối xứng/bất đối xứng, bù trừ thế trận phức tạp).
2. **Sức mạnh của kiến trúc Deep Pairwise (`Stockfish` / `PlentyChess` / `Obsidian` / `Alexandria`):**
   - **Pairwise CReLU (`mul_clamp`):** Chia đôi vector accumulator `512` thành hai nửa `[0..255]` và `[256..512]`, nhân từng cặp sau khi kẹp `[0, QA]` rồi dịch bit (`>> 9`). Cơ chế này tạo ra tương tác bậc 2 trực tiếp giữa các feature trước khi vào lớp ẩn `L1`.
   - **Multi-layer Deep Head (`16 -> 32 -> 8`):**
     - `L1`: `512 (256 STM + 256 NTM) -> 16` (`int8` weights, `int32` accum via `_mm256_dpbusd_epi32` / `_mm256_maddubs_epi16`).
     - **Dual Activation (`SCReLU + CReLU` -> `32`):** Nối `16` neuron SCReLU và `16` neuron CReLU thành `32` đầu vào cho `L2`, giúp mạng giữ cả tín hiệu tuyến tính mượt lẫn độ cong phi tuyến mạnh.
     - `L2`: `32 -> 32` (`float32` FMA/AVX2, ClippedReLU `[0, 1]`).
     - `L3`: `32 -> 1` (theo 8 output buckets đếm quân).
3. **Vừa khít `12 MB` L3 Cache của `i5-1245U`:**
   - Giảm chiều Feature Transformer từ `768` xuống `512` (`8` king input buckets, horizontal mirroring):
     - `FT + Eval` latency trên `i5-1245U`: `~1.2–1.3 us` (tương đương `v5` `768 SCReLU` nhưng biểu diễn giàu hơn hẳn).
     - Tổng working set `1T` (`l0w` hot + `l1w/l2w/l3w` + Accumulator stack + FinnyTable): **`~8.56 MiB`**, chừa `~3.44 MiB` trong `12 MB` L3 cho search tables & code.

---

## 2. Đặc tả Kiến trúc & Lượng tử hóa (Quantization)

### 2.1. Sơ đồ mạng `V9`
```
Input: 768 * 8 King-Mirrored Buckets (hm_bit + BUCKET_LAYOUT[32])
  │
  ▼  Feature Transformer (int16): 6144 -> 512 (STM & NTM)
  │
  ▼  Pairwise CReLU (uint8):
     clamp(acc[0..255], 0, 255) * clamp(acc[256..511], 0, 255) >> 9
     -> 256 (STM) || 256 (NTM) = 512 uint8 inputs
  │
  ▼  L1 (8 Output Buckets, int8 weights): 512 -> 16 (int32)
     dequant: (acc_i32 * 512.0f) / (QA * QA * Q_L1) + l1b
     -> ClippedReLU [0, 1]: x_c = clamp(x, 0, 1)
     -> Dual Activation [0..31]: [x_c^2 (SCReLU, 16), x_c (CReLU, 16)]
  │
  ▼  L2 (8 Output Buckets, float32): 32 -> 32, ClippedReLU [0, 1]
  │
  ▼  L3 (8 Output Buckets, float32): 32 -> 1
  │
  ▼  Output (centipawns): round(out * NETWORK_SCALE)
```

### 2.2. Hằng số Quantization & Scaling (Khớp Bullet <-> C++)
| Thành phần | Giá trị | Ghi chú |
|---|---|---|
| `V9_FT_SIZE` | `512` | Half-FT size (mỗi bên STM/NTM) |
| `V9_L1_IN` | `512` | `256` STM pairwise + `256` NTM pairwise |
| `V9_L1_OUT` | `16` | Số neuron lớp L1 |
| `V9_L2_IN` | `32` | `16` SCReLU + `16` CReLU |
| `V9_L2_OUT` | `32` | Số neuron lớp L2 |
| `QA` | `255` | Scale Feature Transformer (`int16`) |
| `Q_L1` | `64` | Scale trọng số `L1` (`int8`, kẹp `[-127, 127]`) |
| `Pairwise Shift` | `>> 9` (`/ 512`) | Giữ `(255 * 255) >> 9 = 126 <= 127`, an toàn cho `dpbusd` / `maddubs`! |
| `Dequant L1` | `512.0f / (255 * 255 * 64)` | Bù chính xác phép dịch `>> 9` |
| `eval_scale` (Bullet) | `325.0` | Khớp phân bố `test80-BT4` (`+1Q ≈ 1544` -> `~4.75` logits) |
| `NETWORK_SCALE` (C++) | `189.0f` | `1544 * 189 / 325 ≈ 897.9 cp` (khớp `+1Q ≈ 897 cp` của `v5` và các pruning margin trong `search.cpp`) |

> **Cảnh báo Overflow:** Với `L1` dùng `_mm256_maddubs_epi16(u8, i8)` (trên AVX2 không có AVX-VNNI), tích tối đa mỗi phần tử là `126 * 127 = 16,002`; tổng 2 phần tử liên tiếp tối đa `32,004 <= 32,767` (`INT16_MAX`), **không bao giờ tràn int16**!

---

## 3. Định dạng File nhị phân `V9` (`"RSTNNV9\0"`)

C++ (`src/nnue.cpp`) hỗ trợ **Dual-Format** tự động nhận diện qua header:
- **Legacy `v5`:** Không có magic header, kích thước đúng `9,463,312` bytes (`±64` padding).
- **Deep `V9`:** Header `64` bytes + payload theo thứ tự **bucket-major** cho cache locality khi eval:

| Offset | Kiểu | Nội dung |
|---|---|---|
| `0..7` | `char[8]` | Magic `"RSTNNV9\0"` |
| `8..11` | `uint32` | `version = 9` |
| `12..15` | `uint32` | `num_input_buckets = 8` |
| `16..19` | `uint32` | `ft_size = 512` |
| `20..23` | `uint32` | `l1_out = 16` |
| `24..27` | `uint32` | `l2_out = 32` |
| `28..31` | `uint32` | `num_output_buckets = 8` |
| `32..35` | `uint32` | `qa = 255` |
| `36..39` | `uint32` | `q_l1 = 64` |
| `40..43` | `float32` | `network_scale = 189.0f` |
| `44..47` | `uint32` | `crc32` (checksum toàn bộ payload ngay sau header 64B) |
| `48..63` | `uint8[16]` | Reserved (`0`) |
| Payload 1 | `int16[6144 * 512]` | `l0w` |
| Payload 2 | `int16[512]` | `l0b` |
| Payload 3 | `int8[8 * 16 * 512]` | `l1w` (layout `[bucket][neuron_out][in_512]` hoặc `NNZ`-friendly transposed `[bucket][in_block4][neuron_16][4]` — lưu phẳng `[bucket][in_512][out_16]` để C++ pack tối ưu lúc load!) |
| Payload 4 | `float32[8 * 16]` | `l1b` |
| Payload 5 | `float32[8 * 32 * 32]` | `l2w` (`[bucket][out_32][in_32]`) |
| Payload 6 | `float32[8 * 32]` | `l2b` |
| Payload 7 | `float32[8 * 32]` | `l3w` (`[bucket][in_32]`) |
| Payload 8 | `float32[8]` | `l3b` |

Tổng kích thước file `.nnue` V9: **`~6,401,632` bytes (~6.10 MiB)** — nhẹ hơn cả `v5` (~9.02 MiB)!

---

## 4. Kế hoạch Huấn luyện trên Colab A100 (`tools/colab_bullet_train_v9.py`)

- **Framework:** `jw1912/bullet` (`bullet_lib`, Rust CUDA `Chess768` + `KingBuckets` + `pairwise_mul` + `Layer` `L1 -> L2 -> L3`).
- **Dataset (`vondele/linrock_relabel_2` `test80-BT4`):**
  - 3 shards: `test80-2023-05-may-16p.min-v2.v6.binpack`, `test80-2023-06-jun-16p.min-v2.v6.binpack`, `test80-2023-11-nov-16p.min-v2.v6.binpack` (`~40.47 GB` tổng).
  - `--strict-filter` ON (lọc bỏ chiếu, bắt quân không tĩnh, v.v. qua `bullet-utils` / filter chuẩn).
- **Siêu tham số:**
  - `eval_scale = 325.0`
  - `LinearWDL(0.25 -> 0.55)`
  - `power_error(2.5)`
  - Optimizer: `AdamW` với `Warmup(1000 batches)` (nhỏ hơn `batches_per_superbatch` để tương thích cơ chế reset batch mỗi superbatch của Bullet) + `CosineDecayLR`
  - `250` Superbatches + SWA (Stochastic Weight Averaging)
- **Kiểm định an toàn trước khi dùng thật:**
  - Hỗ trợ `--smoke` (test pipeline end-to-end chỉ vài phút trên GPU với dữ liệu nhỏ).
  - Xuất checkpoint sang `rista_v9.nnue` kèm CRC32, chạy script đối chiếu **Python float/int vs C++ `rista.exe` eval parity** trên tập FEN đa dạng (0 sai số làm tròn vượt quá 1 cp) và backup tự động lên Google Drive.
