"""Dataset loading and lightweight validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Union

import pandas as pd
from pandas.errors import EmptyDataError, ParserError


@dataclass
class DataLoader:
    """Load datasets with basic validation and reporting."""

    base_dir: Path = Path(".")

    def load_csv(self, path: Union[str, Path]) -> pd.DataFrame:
        """Load a CSV file from a path and print status messages."""
        file_path = self._resolve_path(path)
        try:
            df = pd.read_csv(file_path)
        except FileNotFoundError as exc:
            self._print_failure(f"File not found: {file_path}")
            raise
        except (EmptyDataError, ParserError) as exc:
            self._print_failure(f"Unable to read CSV: {file_path}")
            raise
        except OSError:
            self._print_failure(f"OS error while reading: {file_path}")
            raise

        print(f"Loaded file: {file_path}")
        return df

    def validate_dataset(self, df: pd.DataFrame) -> None:
        """Validate that the dataset is not empty."""
        if df.empty:
            self._print_failure("Dataset is empty.")
            raise ValueError("Dataset is empty.")

    def get_basic_info(self, df: pd.DataFrame) -> Dict[str, object]:
        """Return basic dataset info and print a friendly summary."""
        info = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
        }

        print("=" * 32)
        print("DATASET LOADED SUCCESSFULLY")
        print("=" * 32)
        print(f"Rows: {info['rows']}")
        print(f"Columns: {info['columns']}")
        print("\nColumn Names:")
        print(info["column_names"])
        return info

    def _resolve_path(self, path: Union[str, Path]) -> Path:
        file_path = Path(path)
        if not file_path.is_absolute():
            file_path = self.base_dir / file_path
        return file_path

    @staticmethod
    def _print_failure(message: str) -> None:
        print("=" * 32)
        print("DATASET LOAD FAILED")
        print("=" * 32)
        print(message)
