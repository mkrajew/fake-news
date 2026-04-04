from pathlib import Path

import typer
from loguru import logger
from tqdm import tqdm
from collections import Counter
import numpy as np

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, DECODER_MODEL_ID
from datasets import load_dataset, load_from_disk

from transformers import AutoTokenizer

app = typer.Typer()


@app.command(
    help="Download the GonzaloA/fake_news train and test splits from Hugging Face and save them to disk."
)
def download(
    output_dir: Path = typer.Argument(
        RAW_DATA_DIR,
        help="Directory to save train, validation, and test splits.",
    ),
) -> None:
    train_dataset = load_dataset("GonzaloA/fake_news", split="train")
    validation_dataset = load_dataset("GonzaloA/fake_news", split="validation")
    test_dataset = load_dataset("GonzaloA/fake_news", split="test")
    train_dataset.save_to_disk(output_dir / "train")
    validation_dataset.save_to_disk(output_dir / "validation")
    test_dataset.save_to_disk(output_dir / "test")
    logger.info("Saved datasets to {}", output_dir.resolve())


def load_saved_split(data_dir: Path, split_name: str):
    path = data_dir / split_name
    try:
        return load_from_disk(path)
    except FileNotFoundError as e:
        logger.error(
            "Cannot load {} split: {}. Download dataset first.",
            split_name,
            e,
        )
        raise typer.Exit(code=1) from None


def load_all_splits(input_dir):
    train = load_saved_split(input_dir, "train")
    val = load_saved_split(input_dir, "validation")
    test = load_saved_split(input_dir, "test")
    return train, val, test


@app.command(
    help="Print dataset info, label samples, class counts, and one training example from saved splits."
)
def inspect(
    data_dir: Path = typer.Argument(
        RAW_DATA_DIR,
        help="Path to the data directory.",
    ),
    token_lengths: bool = typer.Option(
        False,
        "--token-lengths",
        "-t",
        help="Print token length statistics.",
    ),
) -> None:
    train_dataset, validation_dataset, test_dataset = load_all_splits(data_dir)

    typer.echo("Train Dataset:")
    typer.echo(train_dataset)
    typer.echo("\nValidation Dataset:")
    typer.echo(validation_dataset)
    typer.echo("\nTest Dataset:")
    typer.echo(test_dataset)

    train_labels = [e["label"] for e in train_dataset]
    validation_labels = [e["label"] for e in validation_dataset]
    test_labels = [e["label"] for e in test_dataset]
    typer.echo("\nSample labels:")
    typer.echo(train_labels[:20])
    typer.echo(f"Class distribution in the training set:\t{Counter(train_labels)}")
    typer.echo(f"Class distribution in the eval set:\t{Counter(validation_labels)}")
    typer.echo(f"Class distribution in the test set:\t{Counter(test_labels)}")

    if token_lengths and train_dataset[0]["input_ids"]:
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

        def print_lens(dataset, split_name: str):
            typer.echo(f"\nToken length stats ({split_name}):")
            token_lengths = [
                len(tokenizer(text)["input_ids"]) for text in tqdm(dataset["text"])
            ]
            typer.echo(f"Number of examples:\t{len(token_lengths)}")
            typer.echo(f"Min:\t{np.min(token_lengths)}")
            typer.echo(f"Max:\t{np.max(token_lengths)}")
            typer.echo(f"Mean:\t{np.mean(token_lengths)}")
            typer.echo(f"Median:\t{np.median(token_lengths)}")

        print_lens(train_dataset, "train")
        print_lens(validation_dataset, "validation")
        print_lens(test_dataset, "test")

    typer.echo("\nTrain sample:")
    typer.echo(train_dataset[0])


@app.command(
    help="Tokenize saved raw splits with distilbert-base-uncased and write processed datasets to disk."
)
def tokenize_encoder(
    input_dir: Path = typer.Option(
        RAW_DATA_DIR,
        "--input-dir",
        "-i",
        help="Directory with raw saved splits (train, validation, test).",
    ),
    output_dir: Path = typer.Option(
        PROCESSED_DATA_DIR / "encoder",
        "--output-dir",
        "-o",
        help="Directory to save tokenized datasets.",
    ),
) -> None:
    train_dataset = load_saved_split(input_dir, "train")
    validation_dataset = load_saved_split(input_dir, "validation")
    test_dataset = load_saved_split(input_dir, "test")

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True)

    tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
    tokenized_validation_dataset = validation_dataset.map(
        tokenize_function, batched=True
    )
    tokenized_test_dataset = test_dataset.map(tokenize_function, batched=True)

    tokenized_train_dataset.save_to_disk(output_dir / "train")
    tokenized_validation_dataset.save_to_disk(output_dir / "validation")
    tokenized_test_dataset.save_to_disk(output_dir / "test")
    logger.info("Saved tokenized datasets to {}", output_dir.resolve())


@app.command(
    help="Encode sample text with distilbert-base-uncased and print token IDs and string tokens."
)
def test_tokenization(
    text: str = typer.Argument(
        "This is a tokenizer test",
        help="Sample text to tokenize.",
    ),
) -> None:
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    token_ids = tokenizer.encode(text)
    typer.echo(f"Text:\t{text}")
    typer.echo(f"Tokens:\t{token_ids}")
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    typer.echo(f"Tokens:\t{tokens}")


def create_prompt(example, include_label=True):
    target = "yes" if example["label"] == 1 else "no"
    prompt = [
        {
            "role": "system",
            "content": "You are a text classification AI that only replies with 'yes' or 'no'. Do not explain. Only reply with one word - 'yes' if true and 'no' if false.\n",
        },
        {
            "role": "user",
            "content": f"Answer with one word: yes or no. Classify if the information in the following text is true (yes) or false (no):\n{example['text']}\n",
        },
    ]
    if include_label:
        prompt.append({"role": "assistant", "content": target})
    return prompt, target


@app.command(
    help="Tokenize saved raw splits with Phi-4-mini-instruct and write processed datasets to disk."
)
def tokenize_decoder(
    input_dir: Path = typer.Option(
        RAW_DATA_DIR,
        "--input-dir",
        "-i",
        help="Directory with raw saved splits (train, validation, test).",
    ),
    output_dir: Path = typer.Option(
        PROCESSED_DATA_DIR / "decoder",
        "--output-dir",
        "-o",
        help="Directory to save tokenized datasets.",
    ),
) -> None:
    train_dataset, validation_dataset, test_dataset = load_all_splits(input_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        DECODER_MODEL_ID, use_fast=False, padding_side="left"
    )
    logger.info("Tokenizer vocabulary size: {}", tokenizer.vocab_size)

    def tokenize_function(example, train=False):
        prompt, target = create_prompt(example, train)
        text = tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True
        )

        result = tokenizer(text, padding="max_length", truncation=True, max_length=1024)
        result["text"] = text
        result["labels"] = result["input_ids"].copy()
        result["target"] = target
        return result

    def train_tokenize_function(example):
        return tokenize_function(example, train=True)

    tokenized_train_dataset = train_dataset.map(
        train_tokenize_function,
        batched=False,
        num_proc=8,
        remove_columns=["Unnamed: 0", "title"],
    )
    tokenized_validation_dataset = validation_dataset.map(
        train_tokenize_function,
        batched=False,
        num_proc=8,
        remove_columns=["Unnamed: 0", "title"],
    )
    tokenized_test_dataset = test_dataset.map(
        tokenize_function,
        batched=False,
        num_proc=8,
        remove_columns=["Unnamed: 0", "title"],
    )

    tokenized_train_dataset.save_to_disk(output_dir / "train")
    tokenized_validation_dataset.save_to_disk(output_dir / "validation")
    tokenized_test_dataset.save_to_disk(output_dir / "test")
    logger.info("Saved tokenized datasets to {}", output_dir.resolve())


if __name__ == "__main__":
    app()
