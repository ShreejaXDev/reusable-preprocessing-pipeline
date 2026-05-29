"""Dataset analysis utilities for quick diagnostics and reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd


@dataclass
class DataAnalyzer:
    """Analyze datasets and generate a formatted report."""

    def dataset_shape(self, df: pd.DataFrame) -> Tuple[int, int]:
        """Return the dataset shape as (rows, columns)."""
        return int(df.shape[0]), int(df.shape[1])

    def missing_values_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return missing value counts and percentages per column."""
        total_rows = len(df)
        missing_counts = df.isna().sum()
        missing_pct = (missing_counts / total_rows * 100).round(2) if total_rows else 0
        report = pd.DataFrame(
            {"missing": missing_counts, "percent": missing_pct}
        ).sort_values(by="missing", ascending=False)
        return report[report["missing"] > 0]

    def detect_column_types(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """Detect numeric, categorical, and datetime columns."""
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
        categorical_cols = [
            col for col in df.columns if col not in set(numeric_cols + datetime_cols)
        ]
        return {
            "numeric": numeric_cols,
            "categorical": categorical_cols,
            "datetime": datetime_cols,
        }

    def memory_usage(self, df: pd.DataFrame) -> str:
        """Return memory usage formatted in KB or MB."""
        bytes_used = df.memory_usage(deep=True).sum()
        kb = bytes_used / 1024
        if kb < 1024:
            return f"{kb:.1f} KB"
        mb = kb / 1024
        return f"{mb:.1f} MB"

    def cardinality_report(self, df: pd.DataFrame, categorical_cols: List[str]) -> Dict[str, int]:
        """Return unique counts for categorical columns."""
        return {col: int(df[col].nunique(dropna=True)) for col in categorical_cols}

    def generate_full_report(self, df: pd.DataFrame) -> None:
        """Print a formatted analysis report for the dataset."""
        rows, cols = self.dataset_shape(df)
        types = self.detect_column_types(df)
        missing = self.missing_values_report(df)
        memory = self.memory_usage(df)
        cardinality = self.cardinality_report(df, types["categorical"])

        print("=" * 32)
        print("DATASET ANALYSIS REPORT")
        print("=" * 32)
        print("\nDataset Shape:")
        print(f"Rows: {rows}")
        print(f"Columns: {cols}")

        print("\n" + "=" * 32)
        print("MISSING VALUES REPORT")
        print("=" * 32)
        if missing.empty:
            print("No missing values detected.")
        else:
            for column, row in missing.iterrows():
                print(f"{column} -> {int(row['missing'])} missing ({row['percent']:.2f}%)")

        print("\n" + "=" * 32)
        print("COLUMN TYPES")
        print("=" * 32)
        print("Numeric Columns:")
        print(", ".join(types["numeric"]) or "None")
        print("\nCategorical Columns:")
        print(", ".join(types["categorical"]) or "None")
        if types["datetime"]:
            print("\nDatetime Columns:")
            print(", ".join(types["datetime"]))

        print("\n" + "=" * 32)
        print("MEMORY USAGE")
        print("=" * 32)
        print(memory)

        print("\n" + "=" * 32)
        print("CARDINALITY REPORT")
        print("=" * 32)
        if not cardinality:
            print("No categorical columns detected.")
        else:
            for column, unique_count in cardinality.items():
                print(f"{column} -> {unique_count} unique values")
