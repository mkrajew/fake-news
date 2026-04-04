from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from tqdm import tqdm

import torch
import transformers
import numpy as np
import typer


# Load environment variables from .env file if it exists
load_dotenv()

# Paths
PROJ_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PREDICTIONS_DATA_DIR = DATA_DIR / "predictions"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DECODER_MODEL_ID = "microsoft/Phi-4-mini-instruct"

# Configure loguru with tqdm.write
# https://github.com/Delgan/loguru/issues/135
logger.remove(0)
logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===========================================================
# Set seed for reproducibility
# ===========================================================
torch.set_float32_matmul_precision("high")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# GPU operations have a separate seed we also want to set
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # Additionally, some operations on a GPU are implemented stochastic for efficiency
    # We want to ensure that all operations are deterministic on GPU (if used) for reproducibility
    torch.backends.cudnn.determinstic = True
    torch.backends.cudnn.benchmark = False


app = typer.Typer()


@app.command()
def inspect() -> None:
    logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")
    logger.info(
        f"{torch.cuda.get_device_name()=}" if torch.cuda.is_available() else "cpu"
    )
    logger.info(f"PyTorch: {torch.__version__}")
    logger.info(f"HuggingFace Transformers: {transformers.__version__}")


if __name__ == "__main__":
    app()
