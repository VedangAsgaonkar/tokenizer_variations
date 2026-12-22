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

---

## 2. Data-Constrained Scaling (`4 / 16 / 32` Epochs)

Under data repetition (`30k` rows), the ranking inverts. As epoch count and model size grow, **`sp4096_smpl`** becomes the best-performing tokenizer across every `16 ep` and `32 ep` setting—outperforming both parameter-matched `sp4096` (by up to `-18.1` mBPB at `d8 / 32 ep`) and `sp16384` (by up to `-29.5` mBPB), as well as `sp1024`.

![Data-constrained scaling across 4, 16, and 32 epochs](assets/sp4096/fig_sp4096_data.png)

---

## 3. Regime Crossover, Pareto Frontier & Generalization Gap

Comparing `sp4096_smpl` directly against `sp4096_expr` highlights a clean phase transition from compute-constrained (`1x`) to data-constrained (`32 ep`) training. On the fixed-data Pareto frontier (`1x` vs. `32 ep`), `sp4096_smpl` pushes downward-and-left relative to both `sp4096` and `sp1024`, driven by a substantially smaller generalization gap (`Val BPB − Train BPB`) at `32` epochs.

![Regime crossover heatmap, Pareto frontier, and 32-epoch generalization gap](assets/sp4096/fig_sp4096_pareto_crossover.png)

---

## Key Takeaways

- **Vocabulary size is not the whole story:** At a fixed `V = 4096` and identical model parameter count, modifying tokenizer properties reproduces—and improves upon—the compute-vs.-data scaling tradeoff typically associated with changing vocabulary size across orders of magnitude.
- **Strong multi-epoch gains:** `sp4096_smpl` is the #1 tokenizer across all `16 ep` and `32 ep` evaluations, cutting validation BPB by `-9.9` to `-18.1` mBPB vs. standard `sp4096` while keeping generalization gaps markedly lower under repetition.
- **Clean regime separation:** At equal non-embedding FLOPs on unique data, higher-compression vocabularies (`sp16384`, `sp4096`, `sp4096_expr`) remain ahead, whereas under repeated data `sp4096_smpl` shifts the Pareto frontier well beyond both `sp4096` and `sp1024`.
