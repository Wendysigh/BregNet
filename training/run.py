# -*- coding: utf-8 -*-

import os
import sys
from datasets import load_from_disk
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          Trainer)

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(current_dir, '..')))
import fla  # noqa
import gated_breg_delta_rule.models.gated_breg_net  # noqa: registers gated_breg_net
import breg_delta_rule.models.breg_delta_net  # noqa: registers breg_delta_net
import breg_delta_rule.models.breg_delta_net_h2  # noqa: registers breg_delta_net_h2
import breg_delta_rule.models.gated_breg_net_h2  # noqa: registers gated_breg_net_h2
import breg_delta_rule.models.gated_deltanet_h2  # noqa: registers gated_deltanet_h2
from flame.data import DataCollatorForLanguageModeling
from flame.logging import LogCallback, get_logger
from flame.lam_scheduler import LamScheduleCallback
from flame.parser import get_train_args

logger = get_logger(__name__)


def set_train_context_length(model, train_context_length: int) -> None:
    train_context_length = int(train_context_length)
    setattr(model.config, "train_context_length", train_context_length)
    for module in model.modules():
        if hasattr(module, "train_context_length"):
            module.train_context_length = train_context_length


def main():
    args = get_train_args()
    logger.info(args)

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        use_fast=args.use_fast_tokenizer,
        trust_remote_code=True,
        add_bos_token=True,
        add_eos_token=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Add pad token: {}".format(tokenizer.pad_token))
    if args.finetune == 1:
        args.from_config = False
    if args.from_config:
        logger.info("All model params are randomly initialized for from-scratch training.")
        model_config = AutoConfig.from_pretrained(args.model_name_or_path)
        if args.lam is not None:
            setattr(model_config, "lam", float(args.lam))
            logger.info(f"Override model lam -> {float(args.lam)}")
        setattr(model_config, "train_context_length", int(args.context_length))
        model = AutoModelForCausalLM.from_config(model_config)
    else:
        logger.info(f"Loading pretrained checkpoint {args.model_name_or_path}")
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
    set_train_context_length(model, args.context_length)
    logger.info(f"Set train_context_length -> {int(args.context_length)}")
    if args.froze_ffn == 1:
        for name, param in model.named_parameters():
            param.requires_grad = False
            if "self_attn" in name:
                param.requires_grad = True

    model.train()

    trainable_params, all_param = model.num_parameters(only_trainable=True), model.num_parameters()
    # logger.info(f"% of trainable params: {trainable_params:d} / {all_param:d} = {trainable_params / all_param:.2%}")
    logger.info(f"{tokenizer}\n{model}\n{model.config}")

    logger.info(f"Loading the `{args.split}` split directly from the cache {args.cache_dir}...")
    dataset = load_from_disk(args.cache_dir)
    logger.info(f"{dataset}")
    logger.info(f"Shuffling the dataset with seed {args.seed}")
    dataset = dataset.shuffle(seed=args.seed)
    logger.info("Creating the data collator")
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, varlen=args.varlen)
    logger.info(f"{data_collator}")

    if args.lr_scheduler_type == 'cosine_with_min_lr':
        args.lr_scheduler_kwargs = {'min_lr_rate': 0.1}
    if args.lr_scheduler_type == 'warmup_stable_decay':
        args.lr_scheduler_kwargs = {
            'num_stable_steps': args.max_steps * 0.9 - args.warmup_steps,
            'num_decay_steps': args.max_steps * 0.1
        }

    callbacks = [LogCallback()]
    lam_cb = LamScheduleCallback(
        strategy=args.lam_schedule_strategy,
        schedule_steps=args.lam_schedule_steps,
        min_ratio=args.lam_schedule_min_ratio,
    )
    if lam_cb.enabled:
        callbacks.append(lam_cb)


    trainer = Trainer(
        model=model,
        args=args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
        train_dataset=dataset
    )

    results = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()
    tokenizer.save_pretrained(trainer.args.output_dir)

    trainer.log_metrics("train", results.metrics)
    trainer.save_metrics("train", results.metrics)
    trainer.save_state()


if __name__ == "__main__":
    main()
