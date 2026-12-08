
import pandas as pd
from pathlib import Path


def load_dataset(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError("Dataset file not found.")

    extension = file_path.suffix.lower()

    if extension == ".csv":
        df = pd.read_csv(file_path)

    elif extension in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)

    else:
        raise ValueError("Unsupported file format.")

    return df
