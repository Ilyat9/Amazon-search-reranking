# E-Commerce Search Relevance Reranking (Amazon ESCI)

End-to-end search relevance reranking pipeline on the **Amazon Shopping Queries (`amazon-science/esci-data`)** benchmark (`product_locale == 'us'`, `small_version == 1`, **Apache-2.0**), progressing systematically from lexical retrieval (`BM25`) to linear probabilistic modeling (`LogisticRegression`), gradient-boosted learning-to-rank (`LightGBM LambdaRank` + default `CatBoost YetiRank` cross-check), and a fine-tuned neural Cross-Encoder (`ms-marco-MiniLM-L-6-v2`, manual PyTorch `fp16` + `GradScaler` on T4 GPU) with score-calibrated blending.

Full reproducible notebook with preserved outputs: **[`notebooks/esci_reranker.ipynb`](notebooks/esci_reranker.ipynb)**.

---

## 1. Key Results on Official `test` (`181,701` pairs / `8,956` queries)

> **Official ESCI Task 1 gains:** `E = 1.0`, `S = 0.1`, `C = 0.01`, `I = 0.0`.
> **Cold-start diagnostics:** `test` queries split into tertiles by fraction of unseen `product_id` (absent from `train`): `T0` (`<= 0.688`), `T1` (`0.688..0.882`), `T2` (`> 0.882`).
> **`LinNDCG`:** robustness check under linear gains (`0 / 1 / 2 / 3`) without retraining.
> **Throughput (`ms/query`):** amortized batch processing time (`total_time / n_queries`), **not** single-query online p50/p99 latency. Measured on Google Colab (`2× vCPU` for lexical/tabular features & LightGBM, `NVIDIA Tesla T4 15 GB` with `fp16` and `batch_size=512` for MiniLM and CatBoost GPU).

| Stage / Model | `NDCG@10` | `T0` (more seen) | `T1` (mid) | `T2` (cold-start) | `LinNDCG@10` | `MRR@10` (Exact) | `PR-AUC` (Exact) | Throughput (`ms/query`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random (5 seeds, lower bound) | `0.5776` | `0.5621` | `0.5727` | `0.5965` | `0.7613` | `0.6104` | `0.4385` | `0.00` |
| BM25 (4 fields, `train_sub` IDF) | `0.6857` | `0.6595` | `0.6885` | `0.7054` | `0.8195` | `0.7399` | `0.5033` | `4.99` |
| 4-class `LogisticRegression` (L2 → E[gain]) | `0.7098` | `0.6839` | `0.7125` | `0.7293` | `0.8300` | `0.7739` | `0.5824` | `5.00` |
| `CatBoost YetiRank` (32 features, GPU default)* | `0.7261` | `0.6983` | `0.7282` | `0.7479` | `0.8392` | `0.7877` | `0.5960` | `8.78` |
| `LightGBM LambdaRank` (32 features, Optuna) | `0.7280` | `0.7003` | `0.7308` | `0.7489` | `0.8399` | `0.7931` | `0.5958` | `9.06` |
| Zero-shot `ms-marco-MiniLM-L-6-v2` (T4 `fp16`) | `0.7405` | `0.7183` | `0.7412` | `0.7590` | `0.8485` | `0.8099` | `0.6049` | `20.13` |
| Fine-tuned `MiniLM-L-6-v2` (4-class CE → E[gain]) | `0.7780` | `0.7644` | `0.7768` | `0.7912` | `0.8707` | `0.8390` | `0.7058` | `25.78` |
| **Blend (`0.15` LGBM + `0.85` FT-MiniLM, floored z-score)** | **`0.7809`** | **`0.7676`** | **`0.7786`** | **`0.7952`** | **`0.8722`** | **`0.8419`** | `0.6405`** | `34.84` |

*\*Evaluation protocol note:* the primary 7-model benchmark was evaluated once on `test`; the optional default `CatBoost YetiRank` GPU cross-check (zero hyperparameter tuning) was run on `test` afterward.
*\*\*Why `PR-AUC` drops for the Blend while every ranking metric improves:* `PR-AUC` evaluates a single global threshold across all queries. Floored per-query z-score centers each query's scores around `0` to align LGBM and MiniLM scales before mixing, removing cross-query difficulty calibration while improving within-query ordering (`NDCG@10`, `LinNDCG@10`, `MRR@10`).

### Paired Bootstrap 95% Confidence Intervals on `test` (`n_boot = 2,000` over `8,956` queries)

| Comparison | `Δ NDCG@10` | 95% CI |
|---|---:|---:|
| `BM25` vs `Random` | **`+0.1082`** | `[+0.1037, +0.1123]` |
| `LogReg` vs `BM25` | **`+0.0241`** | `[+0.0213, +0.0270]` |
| `CatBoost YetiRank (def)` vs `LogReg` | **`+0.0163`** | `[+0.0139, +0.0186]` |
| `LGBM LambdaRank (tuned)` vs `LogReg` | **`+0.0182`** | `[+0.0155, +0.0209]` |
| `CatBoost (def)` vs `LGBM (tuned)` | `-0.0019` | `[-0.0035, -0.0003]` |
| `Zero-shot MiniLM` vs `LGBM` | **`+0.0125`** | `[+0.0092, +0.0158]` |
| `Fine-tuned MiniLM` vs `Zero-shot MiniLM` | **`+0.0375`** | `[+0.0342, +0.0409]` |
| `Fine-tuned MiniLM` vs `LGBM` | **`+0.0500`** | `[+0.0461, +0.0539]` |
| `Blend` vs `Fine-tuned MiniLM` | **`+0.0029`** | `[+0.0018, +0.0041]` |
| `Blend` vs `LGBM` | **`+0.0529`** | `[+0.0494, +0.0565]` |

### Main Practical Takeaway (Quality vs Throughput)
- **Fast tabular tier (`~8.8–9.1 ms/query` batched):** `LightGBM LambdaRank` on 32 lexical/subword/within-query features gains `+0.1504 NDCG@10` over random (`+0.0423` over `BM25`) with `0.31 ms/query` model scoring (`8.75 ms/query` feature extraction). Default `CatBoost YetiRank` (15.5s GPU train, zero HPO) lands within `0.0019 NDCG@10` (`0.7261` vs `0.7280`) with `0.03 ms/query` model scoring (`8.78 ms/query` end-to-end).
- **GPU Reranker tier (`~25.8 ms/query` batched on T4):** Fine-tuning `MiniLM-L-6-v2` on 4-class ESCI yields the largest single quality leap (`+0.0500 NDCG@10` over LGBM, `+0.0375` over zero-shot MiniLM, `+0.1100 PR-AUC`).
- **Hybrid Blend (`~34.8 ms/query` batched):** Mixing `15%` LightGBM with `85%` Fine-tuned MiniLM adds a small but consistent, statistically significant lift (`+0.0029`, 95% CI `[+0.0018, +0.0041]`).

---

## 2. Dataset Audit & Leakage Controls

- **Source:** `amazon-science/esci-data` (`us`, `small_version == 1`), loaded with `polars` lazy predicate pushdown (`0` unmatched products out of `601,354` rows).
- **Splits (`query_id` overlap = `0` across all splits):**
  - `train_sub`: `335,658` rows / `16,710` queries (`80%` of official `train` via `GroupShuffleSplit(query_id, seed=42)`)
  - `val`: `83,995` rows / `4,178` queries (`20%` of official `train`)
  - `test`: `181,701` rows / `8,956` queries (official `split == 'test'`)
- **Class balance (`train_sub` / `val` / `test`):** `E ≈ 43.3–43.9%`, `S ≈ 35.0–35.3%`, `C ≈ 4.5–4.6%`, `I ≈ 16.7–17.0%`.
- **Missing product fields:** `query` `0.0%`, `product_title` `0.0%`, `product_brand` `4.93%`, `product_bullet_point` `11.66%`, `product_color` `30.76%`, `product_description` `49.93%`.
- **Zero-leakage & cold-start check:**
  - Raw `product_id` is excluded from all models (`21.08%` of unique `test` products appear in `train`; `25.62%` of `test` rows).
  - Note that absolute `NDCG@10` on `T2` is higher even for the random baseline (`0.5965` vs `0.5621` on `T0`). Comparing lift over random across tertiles (`+0.2055` on `T0`, `+0.2059` on `T1`, `+0.1987` on `T2`) shows **no noticeable degradation on cold-start queries**.
  - All corpus statistics (`BM25` document frequencies and average field lengths over unique `train_sub` products, word `TF-IDF`, char 3–4gram `TF-IDF`, `StandardScaler`) are fitted strictly on `train_sub`. Blend scale floors (`global_std`) and `alpha` are estimated strictly on `val`.

---

## 3. Modeling Architecture & Engineering Details

### Stage 1 — Lexical & Linear Baselines
- **BM25** over `title`, `brand`, `color`, `bullet_point` (`k1=1.2, b=0.75`), using unique-product IDF from `train_sub`.
- **4-class `LogisticRegression` (`L2`, `C=0.1`)** inside a `StandardScaler` pipeline on 15 transparent features (condition number `9.7`). Scored by expected ESCI gain:
  $$\hat{s} = 1.0 \cdot \hat{P}(E) + 0.1 \cdot \hat{P}(S) + 0.01 \cdot \hat{P}(C)$$

### Stage 2 — Tabular LTR (`LightGBM LambdaRank` + `Optuna` + `SHAP` + `CatBoost YetiRank`)
- **32 features:** Stage 1 features + `char_wb` (3–4gram) TF-IDF cosine (`query` vs `title`), token prefix overlap, bullet/description completeness flags, candidate count, and within-query `z-score` / normalized `rank` transforms.
- **LightGBM ranking specifics:** integer labels `y ∈ {0, 1, 2, 3}`, explicit `label_gain=[0.0, 0.01, 0.1, 1.0]`, explicit `eval_at=[10]` for early stopping (avoiding LightGBM's default `NDCG@1..5`), and `Optuna` tuning including `lambdarank_truncation_level ∈ [10, 30]` (selected `29`, `num_leaves=48`, `min_child_samples=187`, `reg_alpha=3.80`).
- **CatBoost YetiRank cross-check (same 32 features, default GPU run, no HPO):** trained in `15.5s` (`best_iter=467`, `eval_metric="NDCG:top=10;type=Base"` directly on `[0.0, 0.01, 0.1, 1.0]` gains), reaching `val NDCG@10 = 0.7243` (within noise of tuned LightGBM `0.7250`, 95% CI `[-0.0031, +0.0016]`) and `test NDCG@10 = 0.7261`.
- **Feature interpretability (`SHAP` on `n=5,000` val rows & permutation `NDCG@10` drop):**
  - Top features agree across both methods: **`char_cos_z`** (`mean |SHAP| = 0.1891`, permutation drop `-0.02423 NDCG@10`) and **`cov_any_z`** (`0.1545`, `-0.00849`), followed by `title_len`, `cov_title`, `prefix_cov`, `bullet_chars`, and `brand_in_query` / `bm25_brand`.

### Stage 3 — Neural Reranker (`MiniLM-L-6-v2`, T4 `fp16`) & Blend
- **Input serialization (`max_length=160`, `truncation="only_second"`):**
  `query [SEP] title | brand | color | bullet_point | description` (pre-clipped at 1,200 chars to avoid tokenizing discarded description tails; query is never truncated).
- **Loss & scoring:** Replaced the 1-output MS MARCO head with `num_labels=4` (`ignore_mismatched_sizes=True`), trained full backbone with 4-class **`CrossEntropyLoss`** (`AdamW`, `lr=3e-5`, `weight_decay=0.01` excluding `bias`/`LayerNorm`, 8% linear warmup), and scored via expected gain `1.0·P(E) + 0.1·P(S) + 0.01·P(C)`.
- **T4 GPU `fp16` manual PyTorch loop:** `torch.amp.autocast('cuda', dtype=torch.float16)` + `torch.amp.GradScaler('cuda')` (`unscale_` before `clip_grad_norm_(1.0)`, skipping `scheduler.step()` on AMP scale drops), dynamic padding (`pad_to_multiple_of=8`), mega-batch length bucketing (`40 * B`, `B=64`) on `train_sub`, and length-sorted `torch.inference_mode()` on `val`/`test`.
- **Early stopping:** Epoch 1 achieved **`val NDCG@10 = 0.7768`**; Epoch 2 dipped to `0.7760`, so the Epoch 1 checkpoint was kept.
- **Blend selection on `val`:** Compared **floored per-query z-score** (`denom = max(std_q, 0.25 * global_std_val)`, clipped to `[-3, 3]`) vs **rank averaging**:
  - Floored z-score (`alpha_lgb = 0.15`): `val NDCG@10 = 0.7799` (`+0.0032` over FT-MiniLM, 95% CI `[+0.0014, +0.0050]`)
  - Rank averaging (`alpha_lgb = 0.15`): `val NDCG@10 = 0.7774` (`+0.0007`, CI `[-0.0005, +0.0018]`)
  - Difference (`Floored z-score - Rank avg`): **`+0.0025`**, 95% CI `[+0.0008, +0.0041]` → floored z-score selected.

---

## 4. How to Reproduce

1. Open [`notebooks/esci_reranker.ipynb`](notebooks/esci_reranker.ipynb) in **Google Colab** with a **T4 GPU** runtime (`Runtime → Change runtime type → T4 GPU`).
2. Mount Google Drive (Cell 2) so intermediate parquets, checkpoints, and JSON results persist in `/content/drive/MyDrive/esci_reranker/`.
3. Run all cells top-to-bottom (`Runtime → Run all`). Raw Amazon ESCI parquet files are downloaded automatically from `amazon-science/esci-data`. End-to-end runtime on T4 is ~35–40 minutes (~15 min for 2 epochs of MiniLM fine-tuning).

---

## 5. Diagnostics & Supporting Documents

- **[Notebook (`notebooks/esci_reranker.ipynb`)](notebooks/esci_reranker.ipynb):** Full end-to-end code (25 cells) with preserved execution outputs.
- **[Error Analysis (`docs/error_analysis.md`)](docs/error_analysis.md):** Qualitative inspection of 45 extreme validation queries (`15` CE >> LGBM, `15` LGBM >> CE, `15` joint failures) highlighting hypotheses for where each model excels or fails.
- **[Raw Result JSONs (`results/`)](results/):** Exact JSON files produced by the notebook (`audit_summary.json`, `step2_results.json`, `step3_results.json`, `blend_config.json`, `final_test_results.json`, `catboost_results.json`).
