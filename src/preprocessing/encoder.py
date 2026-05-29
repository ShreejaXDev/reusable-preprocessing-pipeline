"""Reusable categorical encoding utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd
from category_encoders import TargetEncoder
from sklearn.preprocessing import OneHotEncoder


@dataclass
class CategoricalEncoder:
    """Config-driven categorical encoding with auto strategy selection."""

    encoding_strategy: str = "auto"
    cardinality_threshold: int = 10
    low_cardinality_encoding: str = "onehot"
    high_cardinality_encoding: str = "target"
    categorical_columns: List[str] = field(default_factory=list, init=False)
    low_cardinality_columns: List[str] = field(default_factory=list, init=False)
    high_cardinality_columns: List[str] = field(default_factory=list, init=False)
    _onehot_encoder: Optional[OneHotEncoder] = field(default=None, init=False)
    _target_encoder: Optional[TargetEncoder] = field(default=None, init=False)

    def detect_categorical_columns(self, df: pd.DataFrame) -> List[str]:
        """Return detected categorical columns."""
        return df.select_dtypes(exclude=["number"]).columns.tolist()

    def calculate_cardinality(self, df: pd.DataFrame) -> Dict[str, int]:
        """Return unique value counts for categorical columns."""
        columns = self.detect_categorical_columns(df)
        return {col: int(df[col].nunique(dropna=True)) for col in columns}

    def select_encoding_strategy(
        self, df: pd.DataFrame, target_column: Optional[str] = None
    ) -> Dict[str, str]:
        """Select encoding strategy per column based on cardinality and target availability."""
        cardinality = self.calculate_cardinality(df)
        strategy_map: Dict[str, str] = {}
        target_available = bool(target_column) and target_column in df.columns

        for col, unique_count in cardinality.items():
            if self.encoding_strategy.lower() != "auto":
                chosen = self.encoding_strategy.lower()
            elif unique_count <= self.cardinality_threshold:
                chosen = self.low_cardinality_encoding.lower()
            else:
                chosen = self.high_cardinality_encoding.lower()

            if chosen == "target" and not target_available:
                chosen = "onehot"
            strategy_map[col] = chosen

        return strategy_map

    def fit(self, df: pd.DataFrame, target_column: Optional[str] = None) -> "CategoricalEncoder":
        """Fit encoders for categorical columns based on selected strategy."""
        self.categorical_columns = self.detect_categorical_columns(df)
        if target_column and target_column not in df.columns:
            self._print_warning(
                [
                    "Target column not found.",
                    "Falling back to OneHotEncoding for high-cardinality columns.",
                ]
            )
            target_column = None

        strategy_map = self.select_encoding_strategy(df, target_column=target_column)

        self.low_cardinality_columns = [
            col for col in self.categorical_columns if strategy_map.get(col) == "onehot"
        ]
        self.high_cardinality_columns = [
            col for col in self.categorical_columns if strategy_map.get(col) == "target"
        ]

        if self.high_cardinality_columns and not target_column:
            self._print_warning(
                [
                    "Target column not provided.",
                    "Falling back to OneHotEncoding for high-cardinality columns.",
                ]
            )
            self.low_cardinality_columns.extend(self.high_cardinality_columns)
            self.high_cardinality_columns = []

        if self.low_cardinality_columns:
            self._onehot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self._onehot_encoder.fit(df[self.low_cardinality_columns])

        if self.high_cardinality_columns:
            target_series = df[target_column] if target_column else None
            self._target_encoder = TargetEncoder(cols=self.high_cardinality_columns)
            self._target_encoder.fit(df[self.high_cardinality_columns], target_series)

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted encoders and return an encoded DataFrame."""
        if self.categorical_columns and not (self._onehot_encoder or self._target_encoder):
            raise RuntimeError("CategoricalEncoder must be fitted before transform().")

        encoded_parts: List[pd.DataFrame] = []
        remaining = df.drop(columns=self.categorical_columns, errors="ignore")
        if not remaining.empty:
            encoded_parts.append(remaining.reset_index(drop=True))

        if self.low_cardinality_columns and self._onehot_encoder is not None:
            onehot_array = self._onehot_encoder.transform(df[self.low_cardinality_columns])
            onehot_columns = self._onehot_encoder.get_feature_names_out(
                self.low_cardinality_columns
            )
            onehot_df = pd.DataFrame(onehot_array, columns=onehot_columns)
            encoded_parts.append(onehot_df.reset_index(drop=True))

        if self.high_cardinality_columns and self._target_encoder is not None:
            target_df = self._target_encoder.transform(df[self.high_cardinality_columns])
            target_df = target_df.reset_index(drop=True)
            encoded_parts.append(target_df)

        if not encoded_parts:
            return df.copy()

        combined = pd.concat(encoded_parts, axis=1)
        return combined

    def fit_transform(self, df: pd.DataFrame, target_column: Optional[str] = None) -> pd.DataFrame:
        """Fit encoders and transform the dataset."""
        return self.fit(df, target_column=target_column).transform(df)

    def generate_report(self, before_df: pd.DataFrame, after_df: pd.DataFrame) -> None:
        """Print a formatted encoding report."""
        print("=" * 32)
        print("ENCODING REPORT")
        print("=" * 32)

        print("\n" + "-" * 32)
        print("LOW CARDINALITY COLUMNS")
        print("-" * 32)
        if self.low_cardinality_columns:
            for col in self.low_cardinality_columns:
                print(f"{col} -> OneHotEncoding")
        else:
            print("None")

        print("\n" + "-" * 32)
        print("HIGH CARDINALITY COLUMNS")
        print("-" * 32)
        if self.high_cardinality_columns:
            for col in self.high_cardinality_columns:
                print(f"{col} -> TargetEncoding")
        else:
            print("None")

        print("\n" + "-" * 32)
        print("ENCODING SUMMARY")
        print("-" * 32)
        print(f"Original Columns: {before_df.shape[1]}")
        print(f"Encoded Columns: {after_df.shape[1]}")

        print("\n" + "=" * 32)
        print("ENCODING COMPLETED")
        print("=" * 32)

    @staticmethod
    def _print_warning(lines: List[str]) -> None:
        print("[WARNING]")
        for line in lines:
            print(line)


def build_encoder(method: str) -> OneHotEncoder:
    """Return a basic encoder instance for pipeline compatibility."""
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
