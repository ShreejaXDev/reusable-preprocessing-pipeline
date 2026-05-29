"""Reusable outlier detection and treatment utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


@dataclass
class OutlierHandler:
    """Config-driven outlier detection and treatment with fit/transform workflow."""

    method: str
    treatment: str
    zscore_threshold: float = 3.0
    iqr_multiplier: float = 1.5
    numeric_columns: List[str] = field(default_factory=list, init=False)
    _means: Optional[pd.Series] = field(default=None, init=False)
    _stds: Optional[pd.Series] = field(default=None, init=False)
    _lower_bounds: Optional[pd.Series] = field(default=None, init=False)
    _upper_bounds: Optional[pd.Series] = field(default=None, init=False)

    def detect_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        """Return numeric columns detected in the dataset."""
        return df.select_dtypes(include=["number"]).columns.tolist()

    def detect_outliers_zscore(self, df: pd.DataFrame) -> Dict[str, int]:
        """Detect outliers using z-score for numeric columns."""
        means, stds = self._compute_zscore_stats(df)
        if means.empty:
            return {}
        stds = stds.replace(0, np.nan)
        zscores = (df[means.index] - means) / stds
        outlier_mask = zscores.abs() > self.zscore_threshold
        return {col: int(outlier_mask[col].sum()) for col in outlier_mask.columns}

    def detect_outliers_iqr(self, df: pd.DataFrame) -> Dict[str, int]:
        """Detect outliers using IQR for numeric columns."""
        lower, upper = self._compute_iqr_bounds(df)
        if lower.empty:
            return {}
        outlier_mask = (df[lower.index] < lower) | (df[lower.index] > upper)
        return {col: int(outlier_mask[col].sum()) for col in outlier_mask.columns}

    def fit(self, df: pd.DataFrame) -> "OutlierHandler":
        """Fit outlier statistics for the selected method."""
        self.numeric_columns = self.detect_numeric_columns(df)
        if not self.numeric_columns:
            return self

        method = self.method.lower()
        if method == "zscore":
            self._means, self._stds = self._compute_zscore_stats(df)
        elif method == "iqr":
            self._lower_bounds, self._upper_bounds = self._compute_iqr_bounds(df)
        else:
            raise ValueError(f"Unsupported outlier method: {self.method}")

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply outlier treatment based on the fitted statistics."""
        if not self.numeric_columns:
            return df.copy()
        if self._bounds_missing():
            raise RuntimeError("OutlierHandler must be fitted before transform().")

        transformed = df.copy()
        lower, upper = self._get_bounds()

        if self.treatment.lower() == "cap":
            transformed[self.numeric_columns] = transformed[self.numeric_columns].clip(
                lower=lower, upper=upper, axis=1
            )
            return transformed

        if self.treatment.lower() == "remove":
            outlier_mask = (transformed[self.numeric_columns] < lower) | (
                transformed[self.numeric_columns] > upper
            )
            rows_with_outliers = outlier_mask.any(axis=1)
            return transformed.loc[~rows_with_outliers].reset_index(drop=True)

        raise ValueError(f"Unsupported outlier treatment: {self.treatment}")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit outlier statistics and return the treated dataset."""
        return self.fit(df).transform(df)

    def generate_report(self, before_df: pd.DataFrame, after_df: pd.DataFrame) -> None:
        """Print a formatted outlier report before and after treatment."""
        if self.method.lower() == "zscore":
            before_counts = self.detect_outliers_zscore(before_df)
            after_counts = self.detect_outliers_zscore(after_df)
        else:
            before_counts = self.detect_outliers_iqr(before_df)
            after_counts = self.detect_outliers_iqr(after_df)

        print("=" * 32)
        print("OUTLIER DETECTION REPORT")
        print("=" * 32)
        print(f"Method Used: {self.method.upper()}")
        print(f"Treatment Strategy: {self.treatment}")

        print("\n" + "-" * 32)
        print("OUTLIERS DETECTED")
        print("-" * 32)
        self._print_outlier_counts(before_counts)

        print("\n" + "-" * 32)
        print("AFTER TREATMENT")
        print("-" * 32)
        self._print_outlier_counts(after_counts)

        print("\n" + "=" * 32)
        print("OUTLIER HANDLING COMPLETED")
        print("=" * 32)

    def _compute_zscore_stats(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        numeric_cols = self.numeric_columns or self.detect_numeric_columns(df)
        if not numeric_cols:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        means = df[numeric_cols].mean()
        stds = df[numeric_cols].std(ddof=0)
        return means, stds

    def _compute_iqr_bounds(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        numeric_cols = self.numeric_columns or self.detect_numeric_columns(df)
        if not numeric_cols:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        q1 = df[numeric_cols].quantile(0.25)
        q3 = df[numeric_cols].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - self.iqr_multiplier * iqr
        upper = q3 + self.iqr_multiplier * iqr
        return lower, upper

    def _get_bounds(self) -> Tuple[pd.Series, pd.Series]:
        if self.method.lower() == "zscore":
            if self._means is None or self._stds is None:
                raise RuntimeError("OutlierHandler must be fitted before transform().")
            stds = self._stds.replace(0, np.nan)
            lower = self._means - self.zscore_threshold * stds
            upper = self._means + self.zscore_threshold * stds
            return lower, upper
        if self._lower_bounds is None or self._upper_bounds is None:
            raise RuntimeError("OutlierHandler must be fitted before transform().")
        return self._lower_bounds, self._upper_bounds

    def _bounds_missing(self) -> bool:
        if self.method.lower() == "zscore":
            return self._means is None or self._stds is None
        return self._lower_bounds is None or self._upper_bounds is None

    @staticmethod
    def _print_outlier_counts(counts: Dict[str, int]) -> None:
        if not counts or sum(counts.values()) == 0:
            print("No outliers detected.")
            return
        for column, count in counts.items():
            if count > 0:
                print(f"{column} -> {count} outliers")


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip numeric values to quantile bounds to limit extreme outliers."""

    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self._lower_bounds: Optional[pd.Series] = None
        self._upper_bounds: Optional[pd.Series] = None

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self._lower_bounds = df.quantile(self.lower_quantile)
        self._upper_bounds = df.quantile(self.upper_quantile)
        return self

    def transform(self, X):
        df = pd.DataFrame(X)
        if self._lower_bounds is None or self._upper_bounds is None:
            return df
        clipped = df.clip(self._lower_bounds, self._upper_bounds, axis=1)
        return clipped.to_numpy() if isinstance(X, np.ndarray) else clipped
