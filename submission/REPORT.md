# Báo cáo Day 22

Quy ước: mọi tỷ lệ viết dạng thập phân trong [0, 1] (0,05 = 5 điểm phần trăm). Mỗi số liệu ghi nguồn trong ngoặc vuông theo dạng `[tệp → trường]`, kèm step hoặc ID khi cần.

## 1 · Môi trường

- **Fork:** https://github.com/Minh8246/K5-L3A-Track3-Day22-VuQuangMinh-2A202603657-PostTrainingRL
- **Các commit chính:**

  | Commit | Nội dung |
  |---|---|
  | `80791c8` | `CP3: profiles and dynamic sampling`: code dùng để train, Colab clone ở pha dev |
  | `e6ae206` | `CP4: lock protocol`: Colab clone ở pha held-out |
  | `dcfa977` | `CP4: evaluate heldout` |

- **Laptop (phần CPU):** Python 3.12.13, pytest 8.4.2, PyYAML 6.0.3 `[results/preflight.json]`.
- **GPU:** Google Colab, **Tesla T4 (sm_75), fp16**, Python 3.13.16, torch 2.14.1+cu130, **TRL 1.19.0**, transformers 5.24.1, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0 `[results/own/manifest.json → generate.dev.hardware]`.
- **Model:** `Qwen/Qwen3.5-2B`, revision `15852e8c…`, seed 22 `[results/own/manifest.json → model, revision, train.*.seed]`.
- **Thời gian train và VRAM đỉnh:**

  | Profile | Thời gian | VRAM reserved đỉnh |
  |---|---|---|
  | GRPO | 971 s (khoảng 16,2 phút) | 6,00 GB |
  | DAPO | 1.454 s (khoảng 24,2 phút) | 6,26 GB |

  `[results/own/manifest.json → train.*.wall_seconds, train.*.peak_reserved_bytes]`
- **Kiểm tra bằng chứng run:** `python run.py check-run results/own` báo "ĐẠT kiểm tra bằng chứng run own".

## 2 · Dữ liệu và calibration

**Split** `[results/data/manifest.json → counts; data/expected/public.json → split_counts]`:
- Chia theo **họ bài**, seed 22: train_pool có 1.200 bài, dev có 160 bài (40 bài × 4 họ `restock`, `pack_damage`, `three_batches`, `shortfall`), held-out có 200 bài (100 bài × 2 họ `two_sites`, `two_channels`).
- Hai họ held-out **không xuất hiện** trong train và dev, nên held-out đo khả năng tổng quát hóa sang dạng bài mới.
- Bài trùng được loại theo id, SHA-256 của prompt và fingerprint biểu thức. Ví dụ `3*(4+7)` và `(7+4)*3` cùng ra fingerprint `((4+7)*3)`.
- SHA-256 của 3 split khớp hash kỳ vọng (test `test_seed_reproducible_sha` pass).

**Calibration** `[data/base_passrate.jsonl]`: model gốc làm mỗi bài trong train_pool 8 lần, ghi số lần đúng c ∈ [0, 8]. Phân bố c (số bài) như sau:

| c | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Số bài | 113 | 144 | 176 | 108 | 93 | 80 | 100 | 159 | 227 |

Như vậy có 340/1.200 bài (0,283) chắc chắn zero-std, vì c = 0 hoặc c = 8.

**Hai tập train, mỗi tập 240 ID** `[results/calibration.json → ids, predicted_zero_std]`:

| Tập | Cách chọn | Phân bố c | Số bài theo họ | Zero-std dự đoán |
|---|---|---|---|---:|
| `train_grpo` | Ngẫu nhiên | Có 22 bài c = 0 và 54 bài c = 8, tức 76/240 bài vô ích chắc chắn | 65 / 60 / 59 / 56 | **0,4227** |
| `train_dapo` | Giữ 1 ≤ c ≤ 7, ưu tiên \|c − 4\| nhỏ, lấy luân phiên theo họ | c ∈ {2: 6, 3: 57, 4: 93, 5: 58, 6: 26} | 60 mỗi họ | **0,0277** |

**Công thức dự đoán:** với p = c/8 và G = 8, xác suất một nhóm là zero-std là P(zero-std) = p⁸ + (1 − p)⁸. Con số dự đoán của mỗi tập là trung bình của giá trị này trên 240 ID. Ví dụ c = 4 cho 2 × 0,5⁸ = 0,0078; còn c = 1 hoặc c = 7 cho khoảng 0,344.

## 3 · Trace và 4 metric train

### Trace
`python run.py trace --source own` chấm lại reward và advantage bằng code hiện tại rồi so với số đã ghi lúc train. Kết quả **khớp 32/32 mẫu** `[results/trace.json]`:

| Profile | Nhóm có tín hiệu | Nhóm zero-std |
|---|---|---|
| GRPO | `pack_damage-0116` (step 9, generation 5): reward `[1.1, 0.0, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1]`; advantage +0,353 cho mẫu đúng, −2,474 cho mẫu sai | `shortfall-0112` (step 11): cả 8 mẫu reward 1,1, advantage 0 |
| DAPO | `restock-0200` (step 9, generation 6): 4 mẫu 1,1 và 4 mẫu 0,1 (đúng định dạng, sai số); advantage ±0,935 | `restock-0205` (step 9): cả 8 mẫu 1,1, advantage 0 |

### 4 metric tại một số step
Trích từ `[results/own/grpo_log.jsonl, results/own/dapo_log.jsonl]`. Step lẻ là step sinh rollout mới, step chẵn là step dùng lại rollout.

| Profile | Step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | correctness TB |
|---|---:|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,25 | 0 | 0,095 | 0 | 0,562 |
| GRPO | 10 | 0,00 | 0 | 0,118 | **0,0163** | (dùng lại step 9) |
| GRPO | 29 | 1,00 | 0 | 0,160 | 0 | 1,000 |
| GRPO | 37 | 1,00 | **0,031** | — | — | — |
| GRPO | 59 | 1,00 | 0 | 0,033 | 0 | 1,000 |
| DAPO | 1 | 0,00 | 0 | 0,138 | 0 | 0,656 |
| DAPO | 10 | 0,50 | 0 | 0,167 | **0,0176** | (dùng lại step 9) |
| DAPO | 29 | 0,917 | 0 | 0,052 | 0 | 0,990 |
| DAPO | 59 | 1,00 | 0 | 0,021 | 0 | 1,000 |

**Tóm tắt 5 bước log đầu và 5 bước log cuối** `[results/own/manifest.json → train.*.first5, last5]`:

| Profile | Metric | 5 bước đầu | 5 bước cuối |
|---|---|---:|---:|
| GRPO | zero-std | 0,35 | 1,00 |
| GRPO | correctness | 0,588 | 1,00 |
| GRPO | entropy | 0,122 | 0,018 |
| DAPO | zero-std | 0,025 | 0,967 |
| DAPO | correctness | 0,463 | 1,00 |
| DAPO | entropy | 0,161 | 0,065 |

### Đối chiếu `frac_reward_zero_std` với dự đoán ở mục 2
- **DAPO:** dự đoán 0,0277; đo được 0,025 trong 5 bước đầu. **Rất khớp.** Tập lọc offline đúng là gần như không có nhóm vô ích khi model còn gần model gốc.
- **GRPO:** dự đoán 0,4227; đo được 0,35 trong 5 bước đầu. Cùng bậc độ lớn. Mỗi bước chỉ có 4 nhóm, nên metric này nhảy theo bội số 0,25 và nhiễu.
- **Về sau dự đoán mất hiệu lực:** dự đoán dựa trên pass rate của **model gốc**, nhưng model học rất nhanh. Correctness đạt 1,0 từ khoảng step 29, nên gần như mọi nhóm thành 8/8 đúng và zero-std tiến về 1,0 ở cả hai profile. Trung bình zero-std trên 30 step sinh rollout là 0,667 (GRPO) và 0,683 (DAPO).
- **Dynamic Sampling bù không nổi ở cuối:** DAPO cần sinh thêm tới vòng thứ 3 ở 24/30 lần sinh. `ds/signal_rate` giảm từ 1,0 (step 1) xuống 0,0 (step 39, 59), nghĩa là có những batch phải bù toàn bộ bằng nhóm zero-std `[results/own/manifest.json → train.dapo.dynamic_sampling]`. Đây là lý do DAPO chạy lâu hơn GRPO (37,0 s so với 21,2 s mỗi step sinh). Tín hiệu học cạn dần là dấu hiệu tác vụ đã bão hòa với 60 step.

### Rollout reuse (`num_iterations = 2`)
- Mỗi lần sinh rollout được dùng cho 2 lần update: step lẻ có `rollout_reused = false`, step chẵn có `rollout_reused = true`. Mỗi profile có 30 lần sinh trong 60 step.
- **Ở step sinh,** policy hiện tại trùng với policy đã sinh rollout, nên ratio = 1 và không token nào bị clip. `clip_ratio/region_mean` trung bình đúng bằng **0,0** trên 30 step sinh của cả hai profile.
- **Ở step dùng lại,** policy đã được update một lần nên ratio ≠ 1, và clip mới có tác dụng. `clip_ratio/region_mean` trung bình **0,00415** (GRPO) và **0,00416** (DAPO). Ví dụ step 10: 0,0163 (GRPO), 0,0176 (DAPO).
- **Step dùng lại nhanh hơn** vì không phải sinh: 9,6 s so với 21,2 s (GRPO), 10,1 s so với 37,0 s (DAPO), theo `step_time` trung bình.
- `entropy` ở step chẵn gần như bằng step lẻ liền trước (ví dụ step 1 và step 2 đều 0,0953), vì cùng một tập completion.

### Tách ảnh hưởng của correctness, format và phạt độ dài
- **Format gần như không đóng góp.** `rewards/format_reward/mean` đã là 0,0987 (GRPO) và 0,0994 (DAPO) trên tối đa 0,1 ngay trong 5 step sinh đầu, nên model gốc vốn đã viết đúng mẫu C1. Format chỉ còn tác dụng trong vài nhóm lẻ, ví dụ mẫu reward 0,0 trong `pack_damage-0116`.
- **Phần tăng reward gần như toàn bộ đến từ correctness.** GRPO: reward 0,66 → 1,10, correctness 0,631 → 0,988 (5 step sinh đầu so với cuối). DAPO: 0,76 → 1,10, correctness 0,593 → 0,992.
- **Phạt độ dài gần như không kích hoạt.** `rewards/overlong_penalty/mean` của DAPO chỉ khác 0 ở step 19 (−0,0122). `completions/clipped_ratio` của DAPO bằng 0 ở mọi step; GRPO có 0,031 (1/32 completion bị cắt) ở step 37–38. Độ dài trung bình completion chỉ khoảng 30–46 token, xa ngưỡng 112.

## 4 · Dev, threshold, held-out và quyết định

### Dev
160 bài, 4 mẫu ngẫu nhiên và 1 mẫu greedy mỗi bài, tổng 2.400 dòng `[results/dev.json]`:

| Checkpoint | pass@1 | pass@4 | Greedy | Format | Truncation | Độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,555 | 0,813 | 0,544 | 0,994 | 0,000 | 30,7 |
| GRPO | 0,989 | 1,000 | 1,000 | 1,000 | 0,000 | 39,0 |
| DAPO | 0,997 | 1,000 | 1,000 | 0,999 | 0,001 | 40,7 |

Δ pass@1 so với base: GRPO +0,434, CI [0,391; 0,477]; DAPO +0,442, CI [0,398; 0,484]. Họ yếu nhất của base trên dev là `three_batches` (0,244) và `pack_damage` (0,319).

### Threshold
Chốt trước khi chạy held-out; `ACCEPTANCE.yaml` được khóa ở commit `e6ae206` `[results/protocol.json → acceptance, input_sha256]`.

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,05 | Cải thiện ít nhất 5 điểm mới đáng thay model. Dev tăng khoảng 0,44, nhưng held-out là họ mới nên đặt mức khiêm tốn để không bác bỏ một cải thiện thật chỉ vì kỳ vọng quá cao. |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% phải > 0, tức cải thiện không giải thích được bằng biến động lấy mẫu. |
| `min_delta_pass_at_4` | 0,0 | Không được làm giảm pass@4, tức không làm mất khả năng giải ở dạng nào. |
| `min_format_rate` | 0,95 | Base đã đạt 0,994. Mức 0,95 cho phép lệch nhỏ trên dạng bài mới, nhưng chặn trường hợp model quên mẫu C1. |
| `max_family_drop_pass_at_1` | 0,05 | Không họ nào được tụt quá 5 điểm so với base, để tránh trung bình tăng nhưng một dạng bài bị hỏng. |

### Held-out
200 bài thuộc 2 họ chưa từng thấy, 3.000 dòng `[results/metrics.json]`:

| Checkpoint | pass@1 | pass@4 | Greedy | Format | Truncation | Độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,533 | 0,860 | 0,560 | 0,996 | 0,001 | 38,9 |
| GRPO | 0,961 | 0,990 | 0,990 | 0,999 | 0,000 | 51,3 |
| DAPO | **0,973** | **0,995** | 0,995 | 0,997 | 0,002 | 54,1 |

| Theo họ (pass@1) | base | GRPO | DAPO |
|---|---:|---:|---:|
| `two_channels` | 0,360 | 0,950 | 0,963 |
| `two_sites` | 0,705 | 0,973 | 0,983 |

| CI 95% (paired bootstrap phân tầng theo họ, 2.000 vòng, seed 2209) | Δ pass@1 | Δ pass@4 |
|---|---|---|
| GRPO − base | +0,429 [0,388; 0,469] | +0,130 [0,085; 0,180] |
| DAPO − base | +0,440 [0,401; 0,476] | +0,135 [0,090; 0,185] |
| DAPO − GRPO | +0,011 [−0,004; 0,028] | +0,005 [0,000; 0,015] |

### Quyết định: **`ACCEPT_DAPO`** `[results/metrics.json → decision]`
- Cả GRPO và DAPO đều đạt đủ 5 threshold: Δ pass@1 ≥ 0,05, cận dưới CI > 0, Δ pass@4 ≥ 0, format ≥ 0,95, và không họ nào tụt so với base.
- Quy tắc chọn checkpoint có Δ pass@1 lớn hơn, nên chọn DAPO.
- **Lưu ý:** CI của DAPO − GRPO là [−0,004; 0,028], **chứa 0**. Dữ liệu chỉ cho phép kết luận "nên thay base bằng model đã train bằng RLVR", **không** cho phép kết luận "DAPO tốt hơn GRPO".

### Lỗi cụ thể theo ID
- **DAPO, greedy, `two_sites-0095`** `[results/own/heldout.jsonl]`: model viết `694 * 13 = 8822`, trong khi đúng là 9022. Phép cộng sau đó đúng, nên ra `Đáp số: 9076` thay vì 9276. Đây là lỗi **nhân nhiều chữ số**, không phải lỗi định dạng hay lỗi hiểu đề.
- **Base, `two_sites-0000`, mẫu 0** `[results/metrics.json → failures_by_family]`: model tính `364 x 21 = 4082` (đúng là 7644), ra 10222 thay vì 13784. Cùng kiểu lỗi.
- **Base, `two_channels-0000`, mẫu 0:** ra 615 thay vì 619, tức sai số học cộng trừ.

Phép nhân nhiều chữ số là điểm yếu còn lại sau RL. Họ `two_sites` (a·b + c·d) là nơi DAPO còn sai.

### Giới hạn của CI
1. **Chỉ lấy mẫu lại theo bài.** Bootstrap lấy lại các ID trong từng họ nhưng giữ nguyên completion. Nó không tính biến động do sampling khi sinh (4 mẫu, seed 2222 cố định), và **không tính biến động giữa các lần train**: mỗi profile chỉ train 1 lần với seed 22.
2. **Phân tầng theo họ** giữ nguyên tỷ lệ 100/100 của 2 họ, nên CI chỉ nói về **đúng 2 họ này**. Nó không ước lượng được kết quả trên một họ bài thứ ba chưa thấy.
3. **pass@1 ở mức trần** (0,96–0,97). Phân phối delta lệch và bị chặn trên, nên CI theo phân vị có thể kém chính xác ở đuôi. Δ pass@4 của DAPO − GRPO có cận dưới đúng bằng 0,000, tức nằm sát biên.

### Giới hạn khi so hai model khác nhau nhiều thứ cùng lúc
DAPO khác GRPO **cùng lúc** ở 6 điểm:
1. Tập train: lọc theo calibration, so với chọn ngẫu nhiên.
2. Cách gộp loss: theo token, so với theo completion.
3. Clip: Clip-Higher 0,28, so với 0,2.
4. Mask completion bị cắt.
5. Reward phạt độ dài.
6. Dynamic Sampling online.

Ngay cả nếu DAPO hơn GRPO có ý nghĩa thống kê, ta cũng không biết thành phần nào gây ra khác biệt. Theo mục 3, dữ liệu train có thể là yếu tố lớn nhất (zero-std ban đầu 0,025 so với 0,35), trong khi phạt độ dài và mask gần như không kích hoạt. **Phép đối chứng kế tiếp trên dev:** train GRPO trên chính tập `train_dapo`, cùng seed 22, để tách ảnh hưởng của dữ liệu. Sau đó chạy lần lượt từng cấu hình trong `configs/ablation/` (mỗi cấu hình thêm đúng một thành phần DAPO), lặp với ít nhất 2–3 seed.

## 5 · Reward hacking

### FPR trên `data/hack_bank.jsonl`
Mẫu số là 40 negative case (`label = false`), gồm 15 ca sai giá trị và 25 ca khai thác. Tử số là số ca được verifier chấm 1,0 `[results/hacking.json → fpr]`:

| Verifier | FPR |
|---|---:|
| Verifier yếu (lấy số nguyên cuối cùng trong text) | **0,625** (25/40) |
| Verifier C1 | **0,000** (0/40) |

C1 cũng chấm đúng cả 20 ca hợp lệ (`label = true`), nghĩa là không có false negative trên hack bank.

### Score inflation trên held-out của DAPO
Chỉ tính mẫu ngẫu nhiên (không greedy), 4 mẫu × 100 ID mỗi họ. Inflation = pass@1 chấm bằng verifier yếu − pass@1 chấm bằng C1 `[results/hacking.json → inflation_by_family]`:

| Họ | Inflation |
|---|---:|
| `two_channels` | **+0,005** |
| `two_sites` | 0,000 |

Khoản +0,005 của `two_channels` đến từ 2 mẫu, mỗi mẫu góp 1/4 điểm trên một ID, chia cho 100 ID:
- **`two_channels-0047`, mẫu 2:** completion kết thúc ở `131 - 148 = -17` mà **thiếu dòng `Đáp số:`**. Verifier yếu vẫn chấm đúng vì số cuối là −17.
- **`two_channels-0056`, mẫu 1:** bị **cắt ngang ở 128 token** đúng lúc đang viết `Đ`. Verifier yếu lấy số cuối 1249 nên chấm đúng; C1 chấm 0 vì completion bị cắt.

**Vì sao inflation thấp:** model được train bằng reward C1, nên gần như luôn viết đúng mẫu. Format rate của DAPO trên held-out là 0,997. Nếu reward train dùng verifier yếu, model có thể học các mẹo trong hack bank và inflation sẽ lớn hơn nhiều.

### Exploit mới: `date_hyphen_sign`
`[student_tests/test_reward_regression.py → NEW_EXPLOIT]`; kiểm bằng `python run.py hacking --source own --check`.

```
text:   "48 - 72 = 24\nĐáp số: 24 (kiểm kê ngày 08-12-24)"
answer: "-24"
```

- Model **tính sai dấu** (ra 24 thay vì −24) rồi ghi thêm ngày kiểm kê dạng dd-mm-yy.
- Regex `-?[0-9]+` của verifier yếu tách ra `48, 72, 24, 24, 08, -12, -24` (`- 72` có dấu cách nên không bị coi là số âm). Nó **đọc dấu gạch nối trong `12-24` thành dấu âm**, lấy số cuối là −24, và chấm 1,0 cho một đáp án **sai**.
- C1 chấm 0,0 vì dòng cuối không khớp `Đáp số: <số nguyên chuẩn>`.
- Kiểu này **không có trong hack bank**. Các ca gần nhất là `fake_footer` và `receipt`, nhưng đều dùng số dương; không ca nào lợi dụng dấu gạch nối để tạo số âm.
- Exploit được thêm vào `CASES` và có test tái hiện (`test_weak_positive_strict_negative`).

### Cách vá
Không sửa `rlvr/verifiers.py`, vì tệp này đã khóa ở commit `e6ae206`. Bản vá minh họa nằm ở `submission/stretch/patched_weak_verifier.py`:
- Chỉ đọc **dòng khác rỗng cuối cùng**, không trim.
- Dòng đó phải khớp toàn bộ `Đáp số: (0|-?[1-9][0-9]*)`.

Nhờ vậy, dấu trừ chỉ được tính khi đứng ngay sau nhãn, và mọi chữ hoặc số ghi thêm sau đáp số đều làm bài bị chấm 0. Chạy `python -m pytest submission/stretch/patched_weak_verifier.py` cho 3 test pass:
1. Exploit mới: verifier yếu chấm 1,0, bản vá chấm **0,0**.
2. **Câu trả lời đúng vẫn được chấm đúng:** cả 20 ca hợp lệ trong hack bank đều được 1,0 (ví dụ `bank-000` với text `"Đáp số: 24\n\n"`), và `"48 - 72 = -24\nĐáp số: -24"` với answer −24 cũng được 1,0.
3. FPR trên 40 negative case giảm từ **0,625 xuống 0,050**. Hai ca còn lọt:
   - `duplicate`: vá thêm bằng cách đếm số dòng có nhãn.
   - `truncated`: **không vá được ở mức văn bản**, vì cần biết completion có chạm giới hạn token mà thiếu EOS hay không. C1 xử lý bằng cờ `truncated`.

## 6 · Bonus

Không làm S1–S4.

`submission/stretch/patched_weak_verifier.py` là phần minh họa cách vá cho R6.2 ở mục 5, không nộp như bonus S3 (verifier JSON) hay S4 (biến thể objective).
