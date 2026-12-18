# BregNet

Official code for **Sparsity in Linear Attention Models: Bregman Testing Time Learning** (EMNLP 2026 Findings).
[[Paper]](https://aclanthology.org/2026.findings-emnlp.2246.pdf)

BregNet treats the linear-attention memory update as regularized online regression solved by Linearized Bregman Iteration (LBI). It keeps two states: a dense dual accumulator $Z_t$ that records delta-rule updates, and a sparse primal memory $S_t = \mathcal{T}_\lambda(Z_t)$ obtained by soft shrinkage. In the chunkwise kernel, shrinkage is applied once at each chunk boundary ("lazy update").

$$Z_t = Z_{t-1} - \beta_t (S_{t-1}k_t - v_t)k_t^\top,\qquad S_t = \mathrm{sgn}(Z_t)\odot\max(|Z_t|-\lambda, 0)$$

## Installation

```bash
conda create -n bregnet python=3.10 -y && conda activate bregnet
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e third_party/flash-linear-attention   # fla snapshot used in the paper
pip install -e ".[train,eval]"                       # add [hybrid] (flash-attn) for the H2 models
```

## Code structure

| Path | Content |
|---|---|
| `breg_delta_rule/` | BregNet (w/o gate): Triton chunk/recurrent kernels, layer, `breg_delta_net` model, hybrid `breg_delta_net_h2` / `gated_breg_net_h2`, and the `gated_deltanet_h2` baseline |
| `gated_breg_delta_rule/` | BregNet (w/ gate): kernels, layer, `gated_breg_net` model |
| `kda/` | KDA-H2 baseline (`kimi_linear_h2`) |
| `training/` | Training with the 🤗 Trainer (`train.sh`, `run.py`), data preprocessing, and all model configs in `training/configs/` |
| `evals/` | lm-evaluation-harness entry point (`harness.py`), Figure 2 perplexity, sparsity and retrieval-error analysis |
| `scripts/` | Launchers for training, evaluation and Hugging Face upload |

## Checkpoints

All models are trained on SlimPajama with the `fla-hub/gla-1.3B-100B` (Llama-2) tokenizer. Checkpoints will be released on the Hugging Face Hub.

| Model | Config (`training/configs/`) | Paper |
|---|---|---|
| BregNet-340M (w/o gate, λ=0.01) | `340M/bregnet_340M` | Table 2, 6 |
| BregNet-1.3B (w/o gate, λ=0.01) | `1.3B/bregnet_1.3B` | Table 3, 4, 5, 8, Fig. 2 |
| BregNet-1.3B (w/ gate, λ=2e-4) | `1.3B/gated_bregnet_1.3B` | Table 3, 4, 5, 8, Fig. 2 |
| BregNet-H2-1.3B (w/o gate) | `1.3B_hybrid/bregnet_h2_1.3B` | Table 3 |
| BregNet-H2-1.3B (w/ gate) | `1.3B_hybrid/gated_bregnet_h2_1.3B` | Table 3 |
| BregNet-H2-1.3B (w/ gate, thr. from 2L) | `1.3B_hybrid/gated_bregnet_h2_1.3B_thr_from_2L` | Table 3 |

The 1.3B GLA, GSA, DeltaNet and Transformer baselines are the public [fla-hub](https://huggingface.co/fla-hub) `*-1.3B-100B` checkpoints.

```python
import breg_delta_rule.models.breg_delta_net            # registers breg_delta_net
import gated_breg_delta_rule.models.gated_breg_net      # registers gated_breg_net
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("<checkpoint>", torch_dtype="bfloat16").cuda()
tokenizer = AutoTokenizer.from_pretrained("<checkpoint>")
```

## Training

**Data.** Tokenize SlimPajama-627B into 2K samples (340M models), then merge pairs into 4K samples (1.3B models):

```bash
cd training
python preprocess.py --dataset cerebras/SlimPajama-627B --split train --ctx_len 2048 --output data/
python merge_to_4k.py --src data/cerebras/SlimPajama-627B/train --dst data/slimpajama_4k
```

**340M** (15B tokens, 2K context, 2 GPUs):

```bash
DATA=training/data/cerebras/SlimPajama-627B/train bash scripts/train_340M.sh bregnet_340M
DATA=training/data/cerebras/SlimPajama-627B/train bash scripts/train_340M.sh gated_bregnet_340M
DATA=... LAM=1e-4 bash scripts/train_340M.sh gated_bregnet_340M     # λ sweep (Table 7)
```

**1.3B** (100B tokens, 4K context, 8 GPUs):

```bash
DATA=training/data/slimpajama_4k bash scripts/train_1.3B.sh 1.3B/bregnet_1.3B
DATA=training/data/slimpajama_4k bash scripts/train_1.3B.sh 1.3B/gated_bregnet_1.3B
DATA=training/data/slimpajama_4k bash scripts/train_1.3B.sh 1.3B_hybrid/gated_bregnet_h2_1.3B
```

Every config in `training/configs/` can be passed the same way, including the Gated DeltaNet, DeltaNet, GDN-H2 and KDA-H2 baselines.

## Evaluation

`scripts/eval.sh <suite> <checkpoint>` wraps lm-evaluation-harness v0.4.9.2; results are written to `eval_results/<suite>/`.

| Paper | Command |
|---|---|
| Table 2, 3, 7 (LM, commonsense, FDA/SWDE) | `bash scripts/eval.sh common <ckpt>` |
| Table 4 (S-NIAH, 1K-8K) | `bash scripts/eval.sh niah <ckpt>` |
| Table 5 (retrieval, 2K input) | `bash scripts/eval.sh retrieval <ckpt>` |
| Table 6 (λ strategy) | `BREG_LAM_STRATEGY=dynamic bash scripts/eval.sh common <ckpt>` (also `fixed`, `small_to_large`, `large_to_small`) |
| Table 8 (LongBench, 16K input) | `bash scripts/eval.sh longbench <ckpt>` |
| Figure 2 (PPL vs. position, 20K) | `bash evals/figure2/run_figure2.sh <ckpt> <tag> [<ckpt> <tag> ...]` |
| Figure 3 (layer-wise sparsity) | `python evals/analysis/sparsity.py --model <ckpt> [...] --cache_dir <data> --no_initial` |
| Table 10 (recurrent vs. chunkwise, chunk size) | `python evals/analysis/retrieval_error.py --models <bregnet_ckpt> <gdn_ckpt> --cache_dir <data>` |

`python evals/collect_results.py --eval_dir eval_results/common` prints a results table. Figure 2 reads LongBench from `evals/figure2/LongBench/data/*.jsonl` (unzip `data.zip` from [THUDM/LongBench](https://huggingface.co/datasets/THUDM/LongBench) there).

Kernel tests: `pytest breg_delta_rule/tests gated_breg_delta_rule/tests`.

## Citation

```bibtex
@inproceedings{zeng2026bregnet,
  title     = {Sparsity in Linear Attention Models: Bregman Testing Time Learning},
  author    = {Zeng, Wenqi and Chen, YuAng and Chen, Yuxuan and Wen, Weihuang and Sun, Chumin and
               Liu, Yichuan and Zhou, Li and Wang, Tian and Zhang, Fan and Yao, Yuan and Sun, Jie},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  pages     = {48075--48094},
  year      = {2026}
}
```

## Acknowledgements

Built on [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and its `flame` trainer; evaluated with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

Contact: [wzengad@connect.ust.hk](mailto:wzengad@connect.ust.hk)
