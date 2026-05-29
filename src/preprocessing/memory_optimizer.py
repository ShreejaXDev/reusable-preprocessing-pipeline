"""Reusable memory optimization utilities for pandas DataFrames."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import pandas as pd


@dataclass
class MemoryOptimizer:
    """Optimize DataFrame memory usage with safe dtype conversions."""

    optimize_memory: bool = True
    convert_object_to_category: bool = True
    category_conversion_threshold: float = 0.5
    _conversions: List[str] = field(default_factory=list, init=False)

    def get_memory_usage(self, df: pd.DataFrame) -> float:
        """Return memory usage in KB."""
        return df.memory_usage(deep=True).sum() / 1024

    def optimize_integers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Downcast integer columns safely."""
        optimized = df.copy()
        for column in optimized.select_dtypes(include=["int", "int64", "int32"]).columns:
            original_dtype = optimized[column].dtype
            optimized[column] = pd.to_numeric(optimized[column], downcast="integer")
            new_dtype = optimized[column].dtype
            if new_dtype != original_dtype:
                self._conversions.append(f"{column}: {original_dtype} -> {new_dtype}")
        return optimized

    def optimize_floats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Downcast float columns safely."""
        optimized = df.copy()
        for column in optimized.select_dtypes(include=["float", "float64", "float32"]).columns:
            original_dtype = optimized[column].dtype
            optimized[column] = pd.to_numeric(optimized[column], downcast="float")
            new_dtype = optimized[column].dtype
            if new_dtype != original_dtype:
                self._conversions.append(f"{column}: {original_dtype} -> {new_dtype}")
        return optimized

    def optimize_objects(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert low-cardinality object columns to category dtype."""
        if not self.convert_object_to_category:
            return df.copy()

        optimized = df.copy()
        for column in optimized.select_dtypes(include=["object"]).columns:
            unique_ratio = optimized[column].nunique(dropna=True) / max(len(optimized), 1)
            if unique_ratio <= self.category_conversion_threshold:
                original_dtype = optimized[column].dtype
                optimized[column] = optimized[column].astype("category")
                new_dtype = optimized[column].dtype
                if new_dtype != original_dtype:
                    self._conversions.append(f"{column}: {original_dtype} -> {new_dtype}")
        return optimized

    def optimize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all optimization steps to the DataFrame."""
        if not self.optimize_memory:
            return df.copy()

        self._conversions = []
        optimized = self.optimize_integers(df)
        optimized = self.optimize_floats(optimized)
        optimized = self.optimize_objects(optimized)
        return optimized

    def generate_report(self, before_df: pd.DataFrame, after_df: pd.DataFrame) -> None:
        """Print a formatted memory optimization report."""
        before_mem = self.get_memory_usage(before_df)
        after_mem = self.get_memory_usage(after_df)
        reduction = 0 if before_mem == 0 else (before_mem - after_mem) / before_mem * 100

        print("=" * 32)
        print("MEMORY OPTIMIZATION REPORT")
        print("=" * 32)
        print("\nInitial Memory Usage:")
        print(f"{before_mem:.2f} KB")
        print("\nOptimized Memory Usage:")
        print(f"{after_mem:.2f} KB")
        print("\nMemory Reduction:")
        print(f"{reduction:.2f}%")

        print("\n" + "-" * 32)
        print("DATA TYPE CONVERSIONS")
        print("-" * 32)
        if self._conversions:
            for conversion in self._conversions:
                print(conversion)
        else:
            print("No conversions applied.")

        print("\n" + "=" * 32)
        print("OPTIMIZATION COMPLETED")
        print("=" * 32)
