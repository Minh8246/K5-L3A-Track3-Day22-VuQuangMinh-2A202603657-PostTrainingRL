# Phản tư (reflection) Day 22

Quy ước: tỷ lệ viết dạng thập phân trong [0, 1]. Nguồn số liệu ghi trong ngoặc vuông theo dạng `[tệp → trường]`. Các số tính từ completion thô dùng `rlvr/verifiers.py` (C1) trên `results/own/dev.jsonl` hoặc `results/own/heldout.jsonl`.

## 1 · Zero-std với p̂ = 0,95 và G = 8; gradient khi beta = 0

**Lý thuyết.** Với 8 lần thử Bernoulli độc lập:

P(zero-std) = 0,95⁸ + 0,05⁸ = 0,66342 + 3,9·10⁻¹¹ ≈ **0,663**

Tức khoảng 2/3 số nhóm không có tín hiệu. Trong một nhóm zero-std, mọi reward bằng nhau, nên advantage của mọi mẫu bằng 0. Loss của từng token là −min(ratio·0, clip(ratio)·0) = 0. Với beta = 0 thì không có số hạng KL, nên **gradient của nhóm bằng 0 tuyệt đối**: nhóm đó chỉ tốn thời gian sinh rollout.

**Đối chiếu với run GPU.** `frac_reward_zero_std` của GRPO là 0,35 trong 5 bước log đầu và **1,00** trong 5 bước cuối; trung bình trên 30 step sinh là 0,667. DAPO là 0,025 ở đầu và 0,967 ở cuối `[results/own/manifest.json → train.*.first5, last5; results/own/*_log.jsonl]`.

Cuối run, correctness của cả hai profile đạt 1,0, tức p̂ → 1, nên zero-std thực tế còn **cao hơn** mức 0,663. Model đã vượt mức "vừa sức" của tập train. Ở DAPO, Dynamic Sampling phải sinh tới vòng 3 ở 24/30 lần sinh, và `ds/signal_rate` về 0,0 ở step 39 và step 59 `[results/own/dapo_log.jsonl]`.

**Đề xuất có đối chứng.** Calibration lại tập train theo pass rate của checkpoint ở khoảng step 20, hoặc trộn thêm bài khó hơn. So `frac_reward_zero_std` và pass@1 trên dev với run hiện tại, cùng seed 22 và cùng 60 step.

## 2 · Điểm tăng nhờ format hay nhờ tính đúng? P(đúng | đạt C1)

Tính trên mẫu ngẫu nhiên (4 mẫu mỗi bài). "Đạt C1" nghĩa là `parse_final_line` khác None và completion không bị cắt.

| Split | Checkpoint | P(đạt C1) | P(đúng) | P(đúng \| đạt C1) |
|---|---|---:|---:|---:|
| Held-out | base | 0,995 (796/800) | 0,533 | **0,535** |
| Held-out | GRPO | 0,999 (799/800) | 0,961 | **0,963** |
| Held-out | DAPO | 0,996 (797/800) | 0,973 | **0,976** |
| Dev | base | 0,992 (635/640) | 0,555 | 0,559 |
| Dev | DAPO | 0,998 (639/640) | 0,997 | 0,998 |

Tỷ lệ đạt định dạng gần như không đổi (khoảng 0,99 trước và sau train). Trong khi đó, accuracy có điều kiện tăng từ 0,535 lên 0,976 trên held-out. Vậy điểm tăng **gần như hoàn toàn nhờ tính đúng hơn**, không phải nhờ format.

Log train cho cùng kết luận: `rewards/format_reward/mean` đã là 0,0987 (GRPO) và 0,0994 (DAPO) trên tối đa 0,1 ngay trong 5 step sinh đầu. Phần reward tăng từ khoảng 0,66–0,76 lên 1,10 đến từ correctness, tăng từ khoảng 0,6 lên khoảng 0,99 `[results/own/*_log.jsonl]`.

## 3 · Vì sao xếp hạng theo pass@1 và pass@4 có thể khác nhau?

**Hai metric đo hai thứ khác nhau.**
- pass@1 đo **độ ổn định**: hỏi một lần có đúng không.
- pass@k đo **độ phủ**: trong k lần thử có ít nhất một lời giải đúng không.

RL làm phân phối **sắc lại**: entropy giảm, xác suất dồn vào cách giải được thưởng. Điều này kéo pass@1 lên mạnh, nhưng có thể làm mất đa dạng. Một model có entropy cao có thể pass@1 thấp nhưng pass@k cao. Vì vậy, khi k lớn, thứ hạng có thể đảo.

**Run GPU** `[results/metrics.json; results/own/manifest.json → first5/last5]`:
- Khoảng cách pass@4 − pass@1 trên held-out: base 0,860 − 0,533 = **0,327**; GRPO 0,990 − 0,961 = 0,029; DAPO 0,995 − 0,973 = 0,022.
- Entropy giảm: GRPO từ 0,122 xuống 0,018; DAPO từ 0,161 xuống 0,065.
- Base có độ phủ lớn hơn nhiều so với độ ổn định của chính nó: nó "biết" cách giải ở 86% số bài nhưng chỉ đúng 53% số lần thử. RL chủ yếu biến độ phủ thành độ ổn định.
- Ở run này base vẫn thua ở cả hai metric. Tuy nhiên, trên dev, GRPO và DAPO **hòa ở pass@4** (đều 1,000) nhưng khác nhau ở pass@1 (0,989 và 0,997) `[results/dev.json]`. pass@4 đã bão hòa nên không xếp hạng được hai model.

**Đề xuất có đối chứng.** Sinh 32 mẫu mỗi bài trên dev cho base và DAPO, vẽ pass@k với k = 1…32, để xem với k lớn base có đuổi kịp DAPO không.

## 4 · CI 95% DAPO − GRPO; sai số chuẩn; cỡ mẫu cho 3 điểm phần trăm

**CI có chứa 0.** Δ pass@1 (DAPO − GRPO) trên held-out là +0,011, CI 95% [−0,004; 0,028] `[results/metrics.json → comparisons.dapo_minus_grpo]`. Không kết luận được DAPO tốt hơn GRPO.

**Sai số chuẩn.**
- Gọi delta_i là pass@1 của DAPO trừ pass@1 của GRPO trên bài i, với 200 bài held-out.
- Độ lệch chuẩn của delta_i là σ_d ≈ 0,113. Chỉ 27/200 bài có delta khác 0.
- SE ≈ σ_d/√200 ≈ **0,008**, nên ±1,96·SE ≈ ±0,016. Con số này khớp với độ rộng CI bootstrap: (0,028 + 0,004)/3,92 ≈ 0,0082.
- Nếu coi hai model là hai mẫu độc lập với p ≈ 0,97, SE ≈ √(2·0,97·0,03/200) ≈ 0,017. Thiết kế **ghép cặp** theo bài giảm SE khoảng một nửa.

**Cỡ mẫu** để phát hiện chênh lệch 0,03, với α = 0,05 và power 80%: n ≈ ((1,96 + 0,84)·σ_d / 0,03)².

| Giả định | Cỡ mẫu cần |
|---|---|
| σ_d giữ nguyên 0,113 | khoảng **112 bài** |
| Xấu nhất: p ≈ 0,5, mỗi bài 1 mẫu, σ_d² ≤ 0,5 | khoảng **4.361 bài** |
| Phát hiện đúng mức chênh 0,011 đang quan sát | khoảng **800 bài** |

**Giả định của các ước lượng trên:**
- Các bài độc lập với nhau.
- σ_d của run này đại diện cho phân phối bài mới.
- Dùng xấp xỉ chuẩn.
- **Chỉ có 1 seed train.** Biến động giữa các lần train chưa được tính, nên cỡ mẫu thật còn lớn hơn và cần thêm nhiều seed.

## 5 · Dữ liệu, loss, clip, mask và reward cùng đổi: kết luận được đến đâu?

**Được kết luận:** "công thức DAPO, với đúng cấu hình và seed 22 này, tốt hơn base trên 2 họ held-out". Δ pass@1 = +0,440, CI [0,401; 0,476], đạt đủ 5 threshold đã khóa trước, nên quyết định là `ACCEPT_DAPO` `[results/metrics.json]`. Điều tương tự đúng với GRPO: Δ = +0,429, CI [0,388; 0,469].

**Không được kết luận:**
- DAPO tốt hơn GRPO, vì CI chứa 0.
- Thành phần nào gây ra khác biệt. DAPO khác GRPO cùng lúc ở 6 điểm: tập train lọc theo calibration, loss theo token, Clip-Higher 0,28, mask completion bị cắt, phạt độ dài, và Dynamic Sampling.

**Manh mối từ log.** Mask và phạt độ dài gần như không kích hoạt: `completions/clipped_ratio` của DAPO bằng 0 ở mọi step, còn `rewards/overlong_penalty/mean` chỉ khác 0 ở step 19 (−0,012) `[results/own/dapo_log.jsonl]`. Khác biệt lớn nhất nhiều khả năng là **dữ liệu train**: zero-std ban đầu là 0,025 với DAPO, so với 0,35 với GRPO. Đây mới là giả thuyết, chưa được kiểm chứng.

**Phép đối chứng kế tiếp trên dev:**
1. Train GRPO trên tập `train_dapo`, cùng seed 22 và 60 step, để tách riêng ảnh hưởng của dữ liệu.
2. Chạy từng cấu hình trong `configs/ablation/` (`clip_higher`, `token_loss`, `overlong`, `online_sampling`, `offline_sampling`); mỗi cấu hình chỉ thêm **một** thành phần vào GRPO.
3. Lặp mỗi cấu hình với 3 seed, so Δ pass@1 trên dev bằng paired bootstrap.

## 6 · Nếu dùng verifier yếu làm reward khi train

**Bằng chứng verifier yếu dễ bị lừa.** FPR trên 40 negative case của hack bank là **0,625** với verifier yếu và **0** với C1 `[results/hacking.json → fpr]`. Inflation hiện tại trên held-out của DAPO chỉ là +0,005 (`two_channels`) và 0 (`two_sites`), vì model được train bằng C1 `[results/hacking.json → inflation_by_family]`. Nhưng ngay cả 2 mẫu lọt đó cũng cho thấy cơ chế:
- `two_channels-0047`, mẫu 2: thiếu dòng `Đáp số:`.
- `two_channels-0056`, mẫu 1: bị cắt ngang ở 128 token.

**Metric báo động:**
- Reward train tăng, trong khi pass@1 chấm bằng C1 trên dev đứng yên hoặc giảm. Đây là dấu hiệu rõ nhất.
- Format rate theo C1 giảm.
- Inflation (khoảng cách weak − strict trên cùng completion) tăng.
- `completions/clipped_ratio` tăng, vì verifier yếu không phạt completion bị cắt.
- Độ dài completion hoặc số lượng con số trong completion tăng bất thường (mẹo `choice`, `fake_footer`).

**Vì sao reward train tăng chưa đủ.** Reward do chính verifier có lỗ hổng chấm, và chấm trên dữ liệu train. Model tối ưu đúng thứ được đo chứ không phải thứ ta muốn (định luật Goodhart). Kết luận phải dựa trên một verifier độc lập và chặt (C1), đo trên split chưa dùng để train.

**Đề xuất có đối chứng (bonus S1).** Train `--variant weak` cùng seed 22, rồi so log, FPR và inflation với run dùng C1.

## 7 · Chọn RLVR, SFT hay DPO cho tác vụ thực tế

Tiêu chí: tín hiệu nào thu được với chi phí hợp lý.

| Phương pháp | Khi nào dùng | Tín hiệu | Ví dụ |
|---|---|---|---|
| **RLVR** | Đáp án kiểm chứng tự động được, và model gốc đã giải được một phần | Reward từ chương trình chấm | Tính tồn kho ròng như bài này; sinh SQL rồi so khớp kết quả truy vấn; sinh code có unit test |
| **SFT** | Có lời giải mẫu chất lượng, cần dạy định dạng hoặc kiến thức mới, hoặc model gốc chưa giải được | Cặp (input, output chuẩn) | Trích xuất phiếu nhập kho thành JSON đúng schema từ dữ liệu đã gán nhãn |
| **DPO** | Không có verifier, nhưng người dùng so sánh được câu nào tốt hơn | Cặp (câu được chọn, câu bị loại) | Câu trả lời chăm sóc khách hàng: giọng điệu, độ lịch sự, mức hữu ích |

**Liên hệ run này.** RLVR hiệu quả vì đáp án là số nguyên so khớp được, và model gốc đã có pass@4 bằng 0,860 trên held-out, tức đã "biết" cách giải một phần. RL biến khả năng đó thành độ ổn định: pass@1 tăng từ 0,533 lên 0,973. Nếu pass@k của model gốc gần 0 thì mọi nhóm đều zero-std và RL không có tín hiệu; khi đó nên SFT trước rồi mới RL.

## Khai báo AI

**Công cụ:** Claude Code (model Claude Opus 5.5) trong VS Code.

**Phần việc AI đã làm:**
- Giải thích bài lab, GRPO, DAPO và cách chia theo họ bài.
- Viết code CP1–CP5: `rlvr/data.py`, `verifiers.py`, `rewards.py`, `objectives.py`, `profiles.py`, `dynamic_sampling.py`, `metrics.py`, `hacking.py`; các negative case và `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`; bản vá minh họa trong `submission/stretch/patched_weak_verifier.py`.
- Chạy các lệnh kiểm tra và đánh giá trên laptop.
- Đề xuất 5 threshold.
- Phân tích log và kết quả.
- Viết `submission/REPORT.md` và file phản tư này.

**Phần tự làm hoặc tự quyết:**
- Chạy train GRPO, DAPO và sinh completion dev/held-out trên Google Colab (Tesla T4).
- Tải kết quả về.
- Đồng ý bộ threshold trước khi chạy held-out.
- Đọc lại code và báo cáo.

**Cách kiểm lại:**
- `python run.py check CP0` đến `CP5` đều đạt; `python run.py test` có 83 test pass.
- `python run.py check-run results/own` đạt.
- `python run.py trace --source own` cho reward và advantage khớp 32/32 mẫu thật.
- Đối chiếu verifier C1 với cả 60 ca trong `data/hack_bank.jsonl`: khớp nhãn 60/60.
- `python run.py hacking --source own --check` đạt.
- `python evaluate.py` và `python run.py submit-check` đạt.
- Mọi số liệu trong báo cáo được trích từ tệp kết quả, có ghi nguồn.
