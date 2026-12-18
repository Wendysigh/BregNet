"""Merge consecutive 2048-token samples of a pre-tokenized dataset into 4096-token samples.

Used to build the 4K-context training data for the 1.3B models from the 2K SlimPajama cache
produced by `preprocess.py`.
"""

import argparse

from datasets import load_from_disk


def merge_consecutive_pairs(examples):
    input_ids = examples["input_ids"]
    n = (len(input_ids) // 2) * 2
    return {"input_ids": [input_ids[i] + input_ids[i + 1] for i in range(0, n, 2)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="2K-context dataset saved by preprocess.py")
    parser.add_argument("--dst", required=True, help="Output directory for the 4K-context dataset")
    parser.add_argument("--num_proc", type=int, default=64)
    args = parser.parse_args()

    ds = load_from_disk(args.src)
    if len(ds) % 2:
        ds = ds.select(range(len(ds) - 1))

    new_ds = ds.map(
        merge_consecutive_pairs,
        batched=True,
        batch_size=4096,
        num_proc=args.num_proc,
        remove_columns=ds.column_names,
        desc="Merging consecutive pairs into 4096-length samples",
    )
    new_ds.save_to_disk(args.dst, num_proc=args.num_proc)
    print(f"Done: {len(ds)} x 2048 -> {len(new_ds)} x 4096")


if __name__ == "__main__":
    main()
