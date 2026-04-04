from pathlib import Path

import typer
from loguru import logger
from tqdm import tqdm
from collections import Counter

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from datasets import load_dataset, load_from_disk

from transformers import AutoTokenizer

app = typer.Typer()


@app.command(
    help="Download the GonzaloA/fake_news train and test splits from Hugging Face and save them to disk."
)
def download(
    output_dir: Path = RAW_DATA_DIR,
) -> None:
    train_dataset = load_dataset("GonzaloA/fake_news", split="train+validation")
    test_dataset = load_dataset("GonzaloA/fake_news", split="test")
    train_dataset.save_to_disk(output_dir / "train")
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


@app.command(
    help="Print dataset info, label samples, class counts, and one training example from saved splits."
)
def inspect(
    data_dir: Path = RAW_DATA_DIR,
) -> None:
    train_dataset = load_saved_split(data_dir, "train")
    test_dataset = load_saved_split(data_dir, "test")

    typer.echo("Train Dataset:")
    typer.echo(train_dataset)
    typer.echo("\nTest Dataset:")
    typer.echo(test_dataset)

    train_labels = [e["label"] for e in train_dataset]
    test_labels = [e["label"] for e in test_dataset]
    typer.echo("\nSample labels:")
    typer.echo(train_labels[:20])
    typer.echo(f"\nClass distribution in the training set:\t{Counter(train_labels)}")
    typer.echo(f"Class distribution in the test set:\t{Counter(test_labels)}")

    typer.echo("\nTrain sample:")
    typer.echo(train_dataset[0])


@app.command(
    help="Tokenize saved raw splits with distilbert-base-uncased and write processed datasets to disk."
)
def tokenize(
    input_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> None:
    train_dataset = load_saved_split(input_dir, "train")
    test_dataset = load_saved_split(input_dir, "test")

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True)

    tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
    tokenized_test_dataset = test_dataset.map(tokenize_function, batched=True)

    tokenized_train_dataset.save_to_disk(output_dir / "train")
    tokenized_test_dataset.save_to_disk(output_dir / "test")
    logger.info("Saved tokenized datasets to {}", output_dir.resolve())


@app.command(
    help="Encode sample text with distilbert-base-uncased and print token IDs and string tokens."
)
def test_tokenization(
    text: str = "This is a tokenizer test",
) -> None:
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    token_ids = tokenizer.encode(text)
    typer.echo(f"Text:\t{text}")
    typer.echo(f"Tokens:\t{token_ids}")
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    typer.echo(f"Tokens:\t{tokens}")


if __name__ == "__main__":
    app()
