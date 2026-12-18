"""Upload a trained checkpoint (weights, config, tokenizer only) to the Hugging Face Hub.

    python scripts/upload_to_hf.py --checkpoint <dir> --repo_id <namespace>/<name> [--private]

Optimizer states, RNG states and DeepSpeed shards in the checkpoint directory are skipped.
"""

import argparse
import json
import os

from huggingface_hub import HfApi

KEEP = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
]

MODEL_CARD = """---
license: mit
library_name: transformers
tags:
- linear-attention
- bregnet
datasets:
- cerebras/SlimPajama-627B
---

# {name}

`{model_type}` checkpoint from **Sparsity in Linear Attention Models: Bregman Testing Time Learning**
(EMNLP 2026 Findings). [Paper](https://aclanthology.org/2026.findings-emnlp.2246.pdf) | [Code](https://github.com/Wendysigh/BregNet)

Loading requires the model code from the GitHub repository:

```python
import breg_delta_rule.models.breg_delta_net, breg_delta_rule.models.breg_delta_net_h2
import breg_delta_rule.models.gated_breg_net_h2, gated_breg_delta_rule.models.gated_breg_net
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{repo_id}", torch_dtype="bfloat16").cuda()
tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Local checkpoint directory")
    parser.add_argument("--repo_id", required=True, help="Target repo, e.g. <namespace>/BregNet-1.3B")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    files = [f for f in KEEP if os.path.isfile(os.path.join(args.checkpoint, f))]
    if "config.json" not in files or not any(f.startswith("model.safetensors") for f in files):
        raise SystemExit(f"{args.checkpoint} has no config.json / model.safetensors")

    with open(os.path.join(args.checkpoint, "config.json")) as f:
        model_type = json.load(f)["model_type"]

    api = HfApi()
    api.create_repo(args.repo_id, private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=args.checkpoint,
        allow_patterns=files,
        commit_message="Upload BregNet checkpoint",
    )
    api.upload_file(
        repo_id=args.repo_id,
        path_or_fileobj=MODEL_CARD.format(name=args.repo_id.split("/")[-1], model_type=model_type,
                                          repo_id=args.repo_id).encode(),
        path_in_repo="README.md",
    )
    print(f"Uploaded {files} -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
