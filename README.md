# Tokenizer Variations: Compute- vs. Data-Constrained Scaling

This repository explores how tokenizer design—at a **fixed vocabulary size (`V = 4096`)**—shapes language model scaling across two contrasting training regimes:

- **Compute-constrained (`1x`):** a single pass over `600k` unique FineWeb documents.
- **Data-constrained (`4 / 16 / 32` epochs):** repeated passes over `30k` FineWeb documents.

Standard SentencePiece vocabularies (`sp1024`, `sp4096`, `sp16384`) exhibit a sharp tradeoff between these regimes: larger vocabularies win when data is abundant and compute is scarce, while smaller vocabularies generalize better under heavy data repetition. We test whether this tradeoff can be navigated **without changing vocabulary size** by comparing standard SentencePiece baselines against two drop-in `V = 4096` variants trained on the same 5M-document FineWeb corpus with identical SentencePiece formatting and parameter counts:

- **`sp4096_expr`**: an expressivity-oriented `V = 4096` tokenizer targeting compression and single-pass efficiency.
- **`sp4096_smpl`**: a simplicity-oriented `V = 4096` tokenizer trading raw compression for stronger multi-epoch generalization.

All results below evaluate decoder-only Transformer language models across three depths—`d4` (`3.8M`), `d6` (`12.8M`), and `d8` (`30.4M` non-embedding parameters)—with tuned learning rate and weight decay per `(tokenizer, depth, regime)`, measured in validation bits per byte (**val BPB**; lower is better).

---

## 1. Compute-Constrained Scaling (`1x` Unique Data)

Holding non-embedding training FLOPs (`C = 6 N_nonemb D_tok`) equal on a single pass over `600k` unique rows recovers the standard compute-constrained ordering **`sp16384 < sp4096_expr ≈ sp4096 < sp4096_smpl < sp1024`**. `sp4096_expr` tracks standard `sp4096` across scale, while `sp4096_smpl` sits `+14` to `+21` mBPB behind `sp4096` at equal FLOPs yet consistently outperforms FLOPs-matched `sp1024` by `-12.2` to `-27.8` mBPB.

![Compute-constrained scaling vs. non-embedding FLOPs](assets/sp4096/fig_sp4096_compute_flops.png)

| Tokenizer | `V` | Bytes/Tok (`c_T`) | `D_tok` (M) | `d4` / `d6` / `d8` Val BPB | `C_nonemb` (`×10^16` FLOPs) | `α_C` | Equal-FLOPs `Δ` vs. `sp4096(C)` (mBPB) |
|---|---:|---:|---:|---|---|---:|---|
| **sp1024** | 1024 | 2.453 | 827.6 | 1.4799 / 1.3688 / 1.3059 | 1.89 / 6.37 / 15.11 | 0.060 | +48.8 / +33.1 / +34.0 |
| **sp4096** | 4096 | 3.306 | 614.4 | 1.4577 / 1.3533 / 1.2965 | 1.40 / 4.73 / 11.21 | 0.057 | +2.3 / -5.1 / +2.9 |
| **sp16384** | 16384 | 3.991 | 508.9 | 1.4162 / 1.3345 / 1.2867 | 1.16 / 3.92 / 9.29 | 0.046 | -54.8 / -38.5 / -20.8 |
| **sp4096_expr** | 4096 | 3.193 | 636.0 | 1.4498 / 1.3542 / 1.2928 | 1.45 / 4.90 / 11.61 | 0.055 | -2.7 / -1.6 / +1.7 |
| **sp4096_smpl** | 4096 | 2.473 | 821.0 | 1.4521 / 1.3504 / 1.2938 | 1.87 / 6.32 / 14.98 | 0.056 | +20.4 / +14.1 / +21.2 |

---

## 2. Data-Constrained Scaling (`4 / 16 / 32` Epochs)

Under data repetition (`30k` rows), the ranking inverts. As epoch count and model size grow, **`sp4096_smpl`** becomes the best-performing tokenizer across every `16 ep` and `32 ep` setting—outperforming both parameter-matched `sp4096` (by up to `-18.1` mBPB at `d8 / 32 ep`) and `sp16384` (by up to `-29.5` mBPB), as well as `sp1024`.

![Data-constrained scaling across 4, 16, and 32 epochs](assets/sp4096/fig_sp4096_data.png)

| Epochs | Tokenizer | `d4` (3.8M) | `d6` (12.8M) | `d8` (30.4M) |
|---:|---|---:|---:|---:|
| 4 | **sp1024** | 1.5815 | 1.5022 | 1.4709 |
| 4 | **sp4096** | 1.5600 | 1.4959 | 1.4655 |
| 4 | **sp16384** | **1.5313** | **1.4800** | 1.4658 |
| 4 | **sp4096_expr** | 1.5550 | 1.4943 | 1.4657 |
| 4 | **sp4096_smpl** | 1.5553 | 1.4902 | **1.4576** |
| 16 | **sp1024** | 1.5177 | 1.4462 | 1.4310 |
| 16 | **sp4096** | 1.5069 | 1.4487 | 1.4314 |
| 16 | **sp16384** | 1.4964 | 1.4552 | 1.4378 |
| 16 | **sp4096_expr** | 1.4997 | 1.4459 | 1.4259 |
| 16 | **sp4096_smpl** | **1.4962** | **1.4325** | **1.4138** |
| 32 | **sp1024** | 1.5035 | 1.4427 | 1.4238 |
| 32 | **sp4096** | 1.4956 | 1.4476 | 1.4411 |
| 32 | **sp16384** | 1.5018 | 1.4647 | 1.4525 |
| 32 | **sp4096_expr** | 1.4940 | 1.4480 | 1.4398 |
| 32 | **sp4096_smpl** | **1.4857** | **1.4377** | **1.4230** |

---

## 3. Regime Crossover, Pareto Frontier & Generalization Gap

Comparing `sp4096_smpl` directly against `sp4096_expr` highlights a clean phase transition from compute-constrained (`1x`) to data-constrained (`32 ep`) training. On the fixed-data Pareto frontier (`1x` vs. `32 ep`), `sp4096_smpl` pushes downward-and-left relative to both `sp4096` and `sp1024`, driven by a substantially smaller generalization gap (`Val BPB − Train BPB`) at `32` epochs.

![Regime crossover heatmap, Pareto frontier, and 32-epoch generalization gap](assets/sp4096/fig_sp4096_pareto_crossover.png)

**`sp4096_smpl − sp4096_expr` (mBPB; negative = `sp4096_smpl` wins):**

| Depth | `1x` unique | `4 ep` | `16 ep` | `32 ep` |
|---|---:|---:|---:|---:|
| **d4** | +2.3 | +0.3 | -3.5 | -8.3 |
| **d6** | -3.8 | -4.1 | -13.5 | -10.4 |
| **d8** | +1.0 | -8.1 | -12.1 | -16.8 |

**Generalization gap at `32` epochs (`Val BPB − Train BPB`, mBPB):**

| Tokenizer | `d4` Gap | `d6` Gap | `d8` Gap |
|---|---:|---:|---:|
| **sp1024** | 143.2 | 179.9 | 272.5 |
| **sp4096** | 176.9 | 224.2 | 308.4 |
| **sp16384** | 206.8 | 286.5 | 349.8 |
| **sp4096_expr** | 177.9 | 207.5 | 319.0 |
| **sp4096_smpl** | 157.8 | 178.5 | 287.9 |

---

## Key Takeaways

- **Vocabulary size is not the whole story:** At a fixed `V = 4096` and identical model parameter count, modifying tokenizer properties reproduces—and improves upon—the compute-vs.-data scaling tradeoff typically associated with changing vocabulary size across orders of magnitude.
- **Strong multi-epoch gains:** `sp4096_smpl` is the #1 tokenizer across all `16 ep` and `32 ep` evaluations, cutting validation BPB by `-9.9` to `-18.1` mBPB vs. standard `sp4096` while keeping generalization gaps markedly lower under repetition.
- **Clean regime separation:** At equal non-embedding FLOPs on unique data, higher-compression vocabularies (`sp16384`, `sp4096`, `sp4096_expr`) remain ahead, whereas under repeated data `sp4096_smpl` shifts the Pareto frontier well beyond both `sp4096` and `sp1024`.
