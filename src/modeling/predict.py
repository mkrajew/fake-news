from pathlib import Path

import typer
from loguru import logger
from tqdm import tqdm
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
import transformers
from torch.utils.data import DataLoader
import torch
import numpy as np

from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PREDICTIONS_DATA_DIR,
    DECODER_MODEL_ID,
    DEVICE,
)

app = typer.Typer()


def get_model(model_dir: Path):
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(DEVICE)
    model.eval()
    logger.info("Loaded {} on {}", model_dir, DEVICE)
    return model


@app.command(
    help="Run the fine-tuned encoder on the tokenized test set and save labels/preds as NumPy arrays."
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
    predictions_dir: Path = typer.Option(
        PREDICTIONS_DATA_DIR / "encoder-finetuned",
        "--predictions-dir",
        "-p",
        help="Path to save predictions.",
    ),
):
    tokenized_test_dataset = load_from_disk(data_dir / "test")
    logger.info(
        "Loaded tokenized test dataset | rows={}",
        len(tokenized_test_dataset),
    )

    model = get_model(model_dir)

    tokenized_test_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "label"]
    )
    batch_size = 16
    test_dataloader = DataLoader(tokenized_test_dataset, batch_size=batch_size)
    logger.info(
        "Inference dataloader | batch_size={} batches={}",
        batch_size,
        len(test_dataloader),
    )

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc="predict"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    labels = [int(label) for label in all_labels]
    preds = [int(pred) for pred in all_preds]
    logger.info("Inference finished | samples={}", len(preds))

    predictions_dir.mkdir(parents=True, exist_ok=True)
    np.save(predictions_dir / "labels.npy", labels)
    np.save(predictions_dir / "preds.npy", preds)
    logger.info("Predictions saved to {}", predictions_dir.resolve())


@app.command(help="Classify a single piece of text with the encoder model.")
def classify_encoder(
    text: str = typer.Argument(..., help="Text to encode."),
    model_dir: Path = typer.Argument(
        MODELS_DIR / "encoder-finetuned",
        help="Path to the model directory.",
    ),
):
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    encoded = tokenizer(text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    model = get_model(model_dir)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(outputs.logits, dim=-1)
    typer.echo(f"Prediction: {preds.item()}")


@app.command(
    help="Run the zero-shot decoder on the tokenized test set and save predictions as NumPy arrays."
)
def decoder(
    model_dir: Path = typer.Argument(
        MODELS_DIR / "decoder-lora",
        help="Path to the model directory.",
    ),
    data_dir: Path = typer.Argument(
        PROCESSED_DATA_DIR / "decoder",
        help="Path to the data directory.",
    ),
    predictions_dir: Path = typer.Option(
        PREDICTIONS_DATA_DIR / "decoder",
        "--predictions-dir",
        "-p",
        help="Path to save predictions.",
    ),
    zero_shot: bool = typer.Option(
        False,
        "--zero-shot",
        "-z",
        help="Use zero-shot prediction.",
    ),
):
    if zero_shot:
        if predictions_dir == PREDICTIONS_DATA_DIR / "decoder":
            predictions_dir = PREDICTIONS_DATA_DIR / "decoder-zero-shot"
        q_config = transformers.BitsAndBytesConfig(load_in_8bit=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            DECODER_MODEL_ID,
            quantization_config=q_config,
            device_map="auto",
            dtype=torch.float16,
            trust_remote_code=False,
        )
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(model_dir)
    process_decoder_prediction(model, data_dir, predictions_dir)


def process_decoder_prediction(
    model: transformers.AutoModelForCausalLM, data_dir: Path, predictions_dir: Path
):
    model.to(DEVICE)
    model.eval()
    logger.info("Loaded {} on {}", DECODER_MODEL_ID, DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(
        DECODER_MODEL_ID,
        use_fast=False,
        padding_side="left",
        trust_remote_code=False,
    )

    def classify(model, example):
        inputs = torch.tensor([example["input_ids"]]).to(DEVICE)
        attention = torch.tensor([example["attention_mask"]]).to(DEVICE)
        output = model.generate(
            input_ids=inputs, attention_mask=attention, max_new_tokens=10
        )[0]
        generated_tokens = output[inputs.shape[1] :]
        decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        cleaned = decoded.strip().lower()
        cleaned = cleaned.replace(".", "")  # remove any trailing dot
        cleaned = cleaned.replace("<|end|>", "")
        cleaned = cleaned.strip()

        return cleaned

    tokenized_test_dataset = load_from_disk(data_dir / "test")

    preds, labels = [], []

    with torch.no_grad():
        for example in tqdm(tokenized_test_dataset):
            pred = classify(model, example)
            label = example["target"].lower()
            preds.append(pred)
            labels.append(label)

    # Filter valid predictions (just in case model says something unexpected)
    valid = [p in ["yes", "no"] for p in preds]
    filtered_preds = [p for p, v in zip(preds, valid) if v]
    filtered_labels = [l for l, v in zip(labels, valid) if v]

    predictions_dir.mkdir(parents=True, exist_ok=True)
    np.save(predictions_dir / "preds.npy", filtered_preds)
    np.save(predictions_dir / "labels.npy", filtered_labels)
    logger.info("Predictions saved to {}", predictions_dir.resolve())


if __name__ == "__main__":
    app()
