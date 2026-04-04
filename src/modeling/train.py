from pathlib import Path

import typer
from loguru import logger
import numpy as np

from src.config import DEVICE, MODELS_DIR, PROCESSED_DATA_DIR, DECODER_MODEL_ID
from datasets import load_from_disk

import transformers
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
import torch

import random
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from evaluate import load

app = typer.Typer()


def unique_output_dir(preferred: Path) -> Path:
    """Use ``preferred`` if missing; otherwise ``preferred-2``, ``preferred-3``, …"""
    preferred = preferred.expanduser().resolve()
    if not preferred.exists():
        return preferred
    parent, name = preferred.parent, preferred.name
    n = 2
    while True:
        candidate = parent / f"{name}-{n}"
        if not candidate.exists():
            return candidate
        n += 1


@app.command(
    help="Fine-tune DistilBERT for sequence classification on tokenized train/validation data."
)
def encoder(
    model_dir: Path = typer.Argument(
        MODELS_DIR / "encoder-finetuned",
        help="Path to the model directory.",
    ),
    data_dir: Path = typer.Option(
        PROCESSED_DATA_DIR / "encoder",
        "--data-dir",
        "-d",
        help="Path to the data directory.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Print model and TrainingArguments to stdout.",
    ),
    epochs: int = typer.Option(
        2,
        "--epochs",
        "-e",
        help="Number of epochs to train for.",
    ),
):
    requested_out = model_dir.expanduser().resolve()
    model_dir = unique_output_dir(model_dir)
    if model_dir != requested_out:
        logger.info(
            "Output directory already exists ({}); using {} instead",
            requested_out,
            model_dir,
        )

    logger.info("Starting encoder training | device={}", DEVICE)
    tokenized_train_dataset = load_from_disk(data_dir / "train")
    tokenized_eval_dataset = load_from_disk(data_dir / "validation")
    logger.info(
        "Loaded tokenized datasets | train_rows={} test_rows={}",
        len(tokenized_train_dataset),
        len(tokenized_eval_dataset),
    )

    model_name = "distilbert-base-uncased"
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(DEVICE)
    logger.info("Loaded {} with num_labels=2 on {}", model_name, DEVICE)

    if verbose:
        typer.echo("\n")
        typer.echo(model)

    training_args = TrainingArguments(
        output_dir=model_dir,
        eval_strategy="steps",
        report_to="none",  # TODO add logging to wandb
        per_device_eval_batch_size=32,
        per_device_train_batch_size=32,
        logging_steps=200,
        fp16=True,
        num_train_epochs=epochs,
    )

    if verbose:
        typer.echo("\n")
        typer.echo(training_args)

    metric = load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return metric.compute(predictions=predictions, references=labels)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_eval_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(model_dir)

    logger.info(
        "Training finished | checkpoints saved to {}",
        model_dir.resolve(),
    )


@app.command(
    help="Fine-tune Phi-4-mini-instruct for causal language modeling on tokenized train/validation data."
)
def decoder_lora(
    model_dir: Path = typer.Argument(
        MODELS_DIR / "decoder-lora",
        help="Path to the model directory.",
    ),
    data_dir: Path = typer.Argument(
        PROCESSED_DATA_DIR / "decoder",
        help="Path to the data directory.",
    ),
):
    logger.info("Starting decoder LoRA training | device={}", DEVICE)

    logger.info("Loading base model (8-bit, float16, device_map=auto)")
    q_config = transformers.BitsAndBytesConfig(load_in_8bit=True)
    peft_model = transformers.AutoModelForCausalLM.from_pretrained(
        DECODER_MODEL_ID,
        quantization_config=q_config,
        device_map="auto",
        dtype=torch.float16,
        trust_remote_code=False,
    )
    logger.info("Base causal LM loaded")

    linear_module_names = []
    for name, module in peft_model.named_modules():
        if isinstance(module, nn.Linear):
            linear_module_names.append(name)

    half_linear_names = random.sample(
        linear_module_names, len(linear_module_names) // 2
    )
    logger.info(
        "LoRA target_modules | linear_layers={} sampled_half={}",
        len(linear_module_names),
        len(half_linear_names),
    )

    torch.cuda.empty_cache()

    peft_config = {
        "r": 8,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": half_linear_names,
        "modules_to_save": None,
    }
    config = LoraConfig(**peft_config)

    # config = LoraConfig(r=8, lora_alpha=16, target_modules="all-linear",
    #                     bias="none", lora_dropout=0.05, task_type=TaskType.CAUSAL_LM)

    # Utworzenie modelu do efektywnego dostrajania bazując na kopii modelu
    peft_model = get_peft_model(peft_model, config)
    trainable, total = peft_model.get_nb_trainable_parameters()
    logger.info(
        "PEFT LoRA applied | trainable_params={} total_params={}",
        trainable,
        total,
    )

    tokenized_train_dataset = load_from_disk(data_dir / "train")
    tokenized_eval_dataset = load_from_disk(data_dir / "validation")
    logger.info(
        "Loaded tokenized datasets | train_rows={} test_rows={}",
        len(tokenized_train_dataset),
        len(tokenized_eval_dataset),
    )

    tokenizer = AutoTokenizer.from_pretrained(
        DECODER_MODEL_ID,
        use_fast=False,
        padding_side="left",
        trust_remote_code=False,
    )
    logger.info("Tokenizer loaded | padding_side=left")

    report_to = "none"  # TODO add logging to wandb

    trainer = transformers.Trainer(
        model=peft_model,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_eval_dataset,
        args=transformers.TrainingArguments(
            output_dir=model_dir,
            warmup_steps=3,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            max_steps=400,
            learning_rate=2.5e-5,
            optim="paged_adamw_8bit",
            logging_dir=model_dir / "logs",  # Directory for storing logs
            logging_steps=100,
            eval_strategy="steps",  # Evaluate the model every logging step
            eval_steps=50,  # Evaluate and save checkpoints every 50 steps
            do_eval=True,  # Perform evaluation at the end of training
            report_to=report_to,
            per_device_eval_batch_size=2,
        ),
        data_collator=transformers.DataCollatorForLanguageModeling(
            tokenizer, mlm=False
        ),
    )

    torch.cuda.empty_cache()

    peft_model.config.use_cache = (
        False  # Silence the warnings. Please re-enable for inference!
    )
    logger.info("Training started")
    trainer.train()
    peft_model.config.use_cache = True

    trainer.save_model(model_dir)
    logger.info("Training finished | model saved to {}", model_dir)


if __name__ == "__main__":
    app()
