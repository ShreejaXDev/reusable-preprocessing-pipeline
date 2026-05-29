"""Centralized preprocessing pipeline integration utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

from .preprocessing.encoder import CategoricalEncoder
from .preprocessing.memory_optimizer import MemoryOptimizer
from .preprocessing.missing_handler import MissingValueHandler
from .preprocessing.outlier_handler import OutlierHandler
from .utils import load_config


@dataclass
class AutoPreprocessor:
    """Run the full preprocessing workflow with fit/transform support."""

    config_path: str = "config/config.json"

    def __post_init__(self) -> None:
        self.config = load_config(self.config_path)
        self._init_modules()
        self._last_memory_before: Optional[float] = None
        self._last_memory_after: Optional[float] = None
        self._shape_before: Optional[tuple] = None
        self._shape_after: Optional[tuple] = None
        self._pipeline_saved_path: Optional[str] = None
        self.data_before: Optional[pd.DataFrame] = None
        self.data_after_missing: Optional[pd.DataFrame] = None
        self.data_after_outlier: Optional[pd.DataFrame] = None
        self.data_after_encoding: Optional[pd.DataFrame] = None
        self.data_after_memory: Optional[pd.DataFrame] = None

    def _init_modules(self) -> None:
        self.missing_handler = MissingValueHandler(
            numeric_strategy=str(self.config.get("numeric_imputation", "median")),
            categorical_strategy=str(
                self.config.get("categorical_imputation", "most_frequent")
            ),
            knn_neighbors=int(self.config.get("knn_neighbors", 5)),
        )

        self.outlier_handler = OutlierHandler(
            method=str(self.config.get("outlier_method", "iqr")),
            treatment=str(self.config.get("outlier_treatment", "cap")),
            zscore_threshold=float(self.config.get("zscore_threshold", 3)),
            iqr_multiplier=float(self.config.get("iqr_multiplier", 1.5)),
        )

        self.encoder = CategoricalEncoder(
            encoding_strategy=str(self.config.get("encoding_strategy", "auto")),
            cardinality_threshold=int(self.config.get("cardinality_threshold", 10)),
            low_cardinality_encoding=str(
                self.config.get("low_cardinality_encoding", "onehot")
            ),
            high_cardinality_encoding=str(
                self.config.get("high_cardinality_encoding", "target")
            ),
        )

        self.memory_optimizer = MemoryOptimizer(
            optimize_memory=bool(self.config.get("optimize_memory", True)),
            convert_object_to_category=bool(
                self.config.get("convert_object_to_category", True)
            ),
            category_conversion_threshold=float(
                self.config.get("category_conversion_threshold", 0.5)
            ),
        )

    def fit(self, df: pd.DataFrame, target_column: Optional[str] = None) -> "AutoPreprocessor":
        """Fit all preprocessing modules on the dataset."""
        _ = self.missing_handler.fit_transform(df)
        _ = self.outlier_handler.fit_transform(_)
        _ = self.encoder.fit(_, target_column=target_column)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply preprocessing using fitted modules."""
        processed = self.missing_handler.transform(df)
        processed = self.outlier_handler.transform(processed)
        processed = self.encoder.transform(processed)
        processed = self.memory_optimizer.optimize_dataframe(processed)
        return processed

    def fit_transform(
        self, df: pd.DataFrame, target_column: Optional[str] = None
    ) -> pd.DataFrame:
        """Run the full preprocessing workflow with reporting."""
        self.data_before = df.copy()
        self._shape_before = df.shape
        print("=" * 32)
        print("PREPROCESSING PIPELINE EXECUTION")
        print("=" * 32)
        print("\nDataset Shape Before Processing:")
        print(f"Rows: {self._shape_before[0]}")
        print(f"Columns: {self._shape_before[1]}")

        print("\n" + "-" * 32)
        print("[1/5] MISSING VALUE HANDLING")
        print("-" * 32)
        processed = self.missing_handler.fit_transform(df)
        self.data_after_missing = processed.copy()
        self.missing_handler.generate_report(df, processed)
        print("STATUS:\n✓ Missing Value Handling Completed")

        print("\n" + "-" * 32)
        print("[2/5] OUTLIER DETECTION & TREATMENT")
        print("-" * 32)
        treated = self.outlier_handler.fit_transform(processed)
        self.data_after_outlier = treated.copy()
        self.outlier_handler.generate_report(processed, treated)
        print("STATUS:\n✓ Outlier Treatment Completed")

        print("\n" + "-" * 32)
        print("[3/5] CATEGORICAL ENCODING")
        print("-" * 32)
        encoded = self.encoder.fit_transform(treated, target_column=target_column)
        self.data_after_encoding = encoded.copy()
        self.encoder.generate_report(treated, encoded)
        print("STATUS:\n✓ Encoding Completed")

        print("\n" + "-" * 32)
        print("[4/5] MEMORY OPTIMIZATION")
        print("-" * 32)
        self._last_memory_before = self.memory_optimizer.get_memory_usage(encoded)
        optimized = self.memory_optimizer.optimize_dataframe(encoded)
        self.data_after_memory = optimized.copy()
        self._last_memory_after = self.memory_optimizer.get_memory_usage(optimized)
        self.memory_optimizer.generate_report(encoded, optimized)
        print("STATUS:\n✓ Memory Optimization Completed")

        self._shape_after = optimized.shape
        print("\n" + "-" * 32)
        print("[5/5] PIPELINE STORAGE")
        print("-" * 32)
        save_path = str(
            self.config.get("pipeline_save_path", "models/preprocessing_pipeline.pkl")
        )
        self.save_pipeline(save_path)
        print("STATUS:\n✓ Pipeline Saved Successfully")

        self.generate_pipeline_report()
        return optimized

    def save_pipeline(self, path: str) -> None:
        """Save the preprocessing pipeline to disk."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target_path)
        self._pipeline_saved_path = str(target_path)
        print("Pipeline saved successfully at:")
        print(self._pipeline_saved_path)

    @staticmethod
    def load_pipeline(path: str) -> "AutoPreprocessor":
        """Load a saved preprocessing pipeline from disk."""
        return joblib.load(path)

    def generate_pipeline_report(self) -> None:
        """Print the final pipeline execution summary."""
        print("\n" + "=" * 32)
        print("FINAL PREPROCESSING SUMMARY")
        print("=" * 32)

        if self._shape_before and self._shape_after:
            print("\nDataset Shape After Processing:")
            print(f"Rows: {self._shape_after[0]}")
            print(f"Columns: {self._shape_after[1]}")

        if self._last_memory_before is not None and self._last_memory_after is not None:
            reduction = 0
            if self._last_memory_before:
                reduction = (
                    (self._last_memory_before - self._last_memory_after)
                    / self._last_memory_before
                    * 100
                )
            print("\nTotal Memory Reduced:")
            print(f"{reduction:.2f}%")

        print("\nPipeline Execution Successful.")
        print("\n" + "=" * 32)
        print("PREPROCESSING FINISHED")
        print("=" * 32)
