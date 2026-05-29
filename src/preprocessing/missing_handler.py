"""Reusable missing value handling for numeric and categorical data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer


@dataclass
class MissingValueHandler:
    """Config-driven missing value handling with sklearn-style workflow."""

    numeric_strategy: str
    categorical_strategy: str
    knn_neighbors: int = 5
    numeric_imputer: Optional[object] = field(default=None, init=False)
    categorical_imputer: Optional[SimpleImputer] = field(default=None, init=False)
    numeric_columns: List[str] = field(default_factory=list, init=False)
    categorical_columns: List[str] = field(default_factory=list, init=False)

    def detect_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        """Return numeric columns detected in the dataset."""
        return df.select_dtypes(include=["number"]).columns.tolist()

    def detect_categorical_columns(self, df: pd.DataFrame) -> List[str]:
        """Return categorical columns detected in the dataset."""
        numeric_cols = set(self.detect_numeric_columns(df))
        return [col for col in df.columns if col not in numeric_cols]

    def get_missing_summary(self, df: pd.DataFrame) -> pd.Series:
        """Return missing value counts per column."""
        return df.isna().sum().sort_values(ascending=False)

    def fit(self, df: pd.DataFrame) -> "MissingValueHandler":
        """Fit imputers on the dataset."""
        self.numeric_columns = self.detect_numeric_columns(df)
        self.categorical_columns = self.detect_categorical_columns(df)

        self.numeric_imputer = self._build_numeric_imputer(self.numeric_strategy)
        self.categorical_imputer = SimpleImputer(strategy=self.categorical_strategy)

        if self.numeric_columns:
            self.numeric_imputer.fit(df[self.numeric_columns])
        if self.categorical_columns:
            self.categorical_imputer.fit(df[self.categorical_columns])

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the learned imputers to the dataset."""
        if self.numeric_imputer is None or self.categorical_imputer is None:
            raise RuntimeError("MissingValueHandler must be fitted before transform().")

        transformed = df.copy()

        if self.numeric_columns:
            transformed[self.numeric_columns] = self.numeric_imputer.transform(
                transformed[self.numeric_columns]
            )
        if self.categorical_columns:
            transformed[self.categorical_columns] = self.categorical_imputer.transform(
                transformed[self.categorical_columns]
            )

        return transformed

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit the imputers and return the transformed dataset."""
        return self.fit(df).transform(df)

    def generate_report(self, before_df: pd.DataFrame, after_df: pd.DataFrame) -> None:
        """Print a formatted missing value report before and after imputation."""
        before_missing = self.get_missing_summary(before_df)
        after_missing = self.get_missing_summary(after_df)

        print("=" * 32)
        print("MISSING VALUE HANDLING REPORT")
        print("=" * 32)
        print(f"Numeric Strategy: {self.numeric_strategy}")
        print(f"Categorical Strategy: {self.categorical_strategy}")

        print("\n" + "-" * 32)
        print("BEFORE IMPUTATION")
        print("-" * 32)
        self._print_missing_summary(before_missing)

        print("\n" + "-" * 32)
        print("AFTER IMPUTATION")
        print("-" * 32)
        self._print_missing_summary(after_missing)

        print("\n" + "=" * 32)
        print("IMPUTATION COMPLETED")
        print("=" * 32)

    def _build_numeric_imputer(self, strategy: str) -> object:
        strategy = strategy.lower()
        if strategy == "knn":
            return KNNImputer(n_neighbors=self.knn_neighbors)
        if strategy in {"mean", "median", "most_frequent"}:
            return SimpleImputer(strategy=strategy)
        raise ValueError(f"Unsupported numeric imputation strategy: {strategy}")

    @staticmethod
    def _print_missing_summary(missing: pd.Series) -> None:
        if missing.empty or missing.sum() == 0:
            print("No missing values found.")
            return
        for column, count in missing.items():
            if count > 0:
                print(f"{column} -> {int(count)} missing")
