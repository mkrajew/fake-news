from pathlib import Path

import typer
from loguru import logger
from tqdm import tqdm
import numpy as np

from src.config import DEVICE, MODELS_DIR, PROCESSED_DATA_DIR, DECODER_MODEL_ID
from datasets import load_from_disk

import transformers
from transformers import AutoModelForSequenceClassification
from transformers import TrainingArguments
from transformers import Trainer
import torch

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


@app.command()
def decoder():
    q_config = transformers.BitsAndBytesConfig(load_in_8bit=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        DECODER_MODEL_ID,
        quantization_config=q_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )


if __name__ == "__main__":
    app()
