from pathlib import Path

import typer
from loguru import logger
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
from transformers import AutoModelForSequenceClassification

from src.config import (
    FIGURES_DIR,
    PREDICTIONS_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    DEVICE,
)
from src.modeling.predict import get_model
from src.dataset import load_from_disk

from sklearn.manifold import TSNE
import umap

BASE_ENCODER_NAME = "distilbert-base-uncased"

app = typer.Typer()


@app.command(help="Plot a confusion matrix from saved encoder predictions.")
def encoder(
    input_path: Path = typer.Argument(
        PREDICTIONS_DATA_DIR / "encoder-finetuned", help="Path to the input directory."
    ),
    save: bool = typer.Option(False, "--save", "-s", help="Save the plot."),
    save_dir: Path = typer.Option(
        FIGURES_DIR / "encoder-finetuned",
        "--save-dir",
        "-d",
        help="Path to the output directory.",
    ),
):
    labels = np.load(input_path / "labels.npy")
    preds = np.load(input_path / "preds.npy")
    cm = confusion_matrix(labels, preds, labels=[1, 0])
    lbls = ["true", "fake"]
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=lbls, yticklabels=lbls
    )
    plt.title("Confusion matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.show()
    if save:
        save_dir.mkdir(parents=True, exist_ok=True)
        fig_path = save_dir / "confusion_matrix.png"
        plt.savefig(fig_path, bbox_inches="tight", dpi=150)
        plt.close()
        logger.info("Confusion matrix saved to {}", fig_path.resolve())


def compute_emb(tokenized_text, model, device):
    tokenized_text = torch.tensor(tokenized_text).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tokenized_text)
        # Pierwsza pozycja (0) w sekwencji odpowiada reprezentacji tokenu [CLS]
        text_embedding = outputs.last_hidden_state[:, 0].squeeze(0)
        return text_embedding


def compute_embeddings(dataset, model, device):
    bert_model = model.distilbert
    bert_model.eval()

    embeddings = None
    class_labels = []

    n = 1000
    for i in tqdm(range(n)):
        class_labels.append(dataset[i]["label"])
        embedding = compute_emb(dataset[i]["input_ids"], bert_model, device)
        embedding = embedding.detach().cpu().numpy()
        if embeddings is None:
            embeddings = np.zeros((n, embedding.shape[0]), dtype=embedding.dtype)
        else:
            embeddings[i] = embedding

    return embeddings, class_labels


def plot_embedding_projections(
    embeddings,
    class_labels,
    *,
    title: str = "2D projection of text embeddings",
    save_path: Path | None = None,
):
    assert embeddings.shape[1] == 2
    unique = np.unique(class_labels)
    class_names = list(set(class_labels))
    colors = [plt.cm.jet(float(i) / max(unique)) for i in unique]
    marker = "x"

    plt.figure(figsize=(7, 5))
    for i, c in enumerate(class_names):
        mask = [e == c for e in class_labels]
        plt.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            c=colors[i],
            label=str(c),
            marker=marker,
        )

    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info("Figure saved to {}", save_path.resolve())
    plt.show()
    if save_path is not None:
        plt.close()


def load_encoder_for_embeddings(random_init: bool):
    if random_init:
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_ENCODER_NAME, num_labels=2
        )
        model.to(DEVICE)
        model.eval()
        logger.info(
            "Loaded {} (no fine-tuned checkpoint) on {}",
            BASE_ENCODER_NAME,
            DEVICE,
        )
        return model
    return get_model(MODELS_DIR / "encoder-finetuned")


@app.command(
    help="Project DistilBERT [CLS] embeddings with t-SNE and UMAP on a test subset."
)
def plot_embeddings(
    data_dir: Path = typer.Argument(
        PROCESSED_DATA_DIR, help="Path to the data directory."
    ),
    save: bool = typer.Option(False, "--save", "-s", help="Save plots to PNG files."),
    save_dir: Path = typer.Option(
        FIGURES_DIR / "encoder-finetuned",
        "--save-dir",
        "-d",
        help="Output directory when using --save.",
    ),
    random: bool = typer.Option(
        False,
        "--random",
        "-r",
        help="Use base DistilBERT without the fine-tuned checkpoint (for comparison).",
    ),
):
    tokenized_test_dataset = load_from_disk(data_dir / "test")
    model = load_encoder_for_embeddings(random)
    embeddings, class_labels = compute_embeddings(tokenized_test_dataset, model, DEVICE)
    logger.info("Embeddings shape: {}", embeddings.shape[1])

    tsne = TSNE(n_components=2, perplexity=50)
    embeddings_2d_tsne = tsne.fit_transform(embeddings)

    reducer = umap.UMAP()
    embeddings_2d_umap = reducer.fit_transform(embeddings)

    save_suffix = "_random" if random else ""
    tsne_path = save_dir / f"embedding_tsne{save_suffix}.png" if save else None
    umap_path = save_dir / f"embedding_umap{save_suffix}.png" if save else None
    encoder_label = (
        f"base {BASE_ENCODER_NAME} (not fine-tuned)" if random else "fine-tuned encoder"
    )
    plot_embedding_projections(
        embeddings_2d_tsne,
        class_labels,
        title=f"t-SNE — {encoder_label} (test subset)",
        save_path=tsne_path,
    )
    plot_embedding_projections(
        embeddings_2d_umap,
        class_labels,
        title=f"UMAP — {encoder_label} (test subset)",
        save_path=umap_path,
    )


if __name__ == "__main__":
    app()
