"""Visualization utilities for preprocessing reports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


@dataclass
class PreprocessingVisualizer:
    """Create and save preprocessing visualizations."""

    reports_dir: Path = Path("reports")

    def __post_init__(self) -> None:
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def plot_missing_values_before(self, df: pd.DataFrame) -> None:
        """Plot missing values before preprocessing."""
        self._plot_missing_heatmap(df, self.reports_dir / "missing_values_before.png")
        self._plot_missing_bar(df, self.reports_dir / "missing_values_before_bar.png")

    def plot_missing_values_after(self, df: pd.DataFrame) -> None:
        """Plot missing values after preprocessing."""
        self._plot_missing_heatmap(df, self.reports_dir / "missing_values_after.png")
        self._plot_missing_bar(df, self.reports_dir / "missing_values_after_bar.png")

    def plot_outliers_before(self, df: pd.DataFrame) -> None:
        """Plot outliers before treatment using boxplots."""
        self._plot_outliers(df, self.reports_dir / "outliers_before.png")

    def plot_outliers_after(self, df: pd.DataFrame) -> None:
        """Plot outliers after treatment using boxplots."""
        self._plot_outliers(df, self.reports_dir / "outliers_after.png")

    def plot_memory_comparison(self, before_kb: float, after_kb: float) -> None:
        """Plot memory usage comparison before vs after."""
        plt.figure(figsize=(6, 4))
        labels = ["Before", "After"]
        values = [before_kb, after_kb]
        plt.bar(labels, values, color=["#4C72B0", "#55A868"])
        plt.title("Memory Usage Comparison")
        plt.ylabel("Memory (KB)")
        reduction = 0 if before_kb == 0 else (before_kb - after_kb) / before_kb * 100
        plt.xlabel(f"Reduction: {reduction:.2f}%")
        output_path = self.reports_dir / "memory_comparison.png"
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    def plot_column_distribution(self, df: pd.DataFrame) -> None:
        """Plot distribution of numeric, categorical, and datetime columns."""
        numeric_count = len(df.select_dtypes(include=["number"]).columns)
        datetime_count = len(df.select_dtypes(include=["datetime", "datetimetz"]).columns)
        categorical_count = len(df.columns) - numeric_count - datetime_count

        plt.figure(figsize=(6, 4))
        labels = ["Numeric", "Categorical", "Datetime"]
        values = [numeric_count, categorical_count, datetime_count]
        plt.bar(labels, values, color=["#4C72B0", "#C44E52", "#8172B3"])
        plt.title("Column Type Distribution")
        plt.ylabel("Column Count")
        output_path = self.reports_dir / "column_distribution.png"
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    def plot_cardinality(self, df: pd.DataFrame, top_n: int = 20) -> None:
        """Plot cardinality for categorical columns."""
        categorical_cols = df.select_dtypes(exclude=["number"]).columns
        if len(categorical_cols) == 0:
            print("[WARNING]")
            print("No categorical columns found for cardinality plot.")
            return

        cardinality = (
            df[categorical_cols]
            .nunique(dropna=True)
            .sort_values(ascending=False)
            .head(top_n)
        )

        plt.figure(figsize=(8, 4))
        plt.bar(cardinality.index.astype(str), cardinality.values, color="#4C72B0")
        plt.title("Categorical Cardinality (Top Columns)")
        plt.ylabel("Unique Values")
        plt.xticks(rotation=45, ha="right")
        output_path = self.reports_dir / "cardinality_report.png"
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    def save_all_visualizations(
        self,
        before_df: pd.DataFrame,
        after_missing_df: pd.DataFrame,
        before_outlier_df: pd.DataFrame,
        after_outlier_df: pd.DataFrame,
        before_memory_kb: float,
        after_memory_kb: float,
    ) -> None:
        """Generate and save all required visualizations."""
        print("Generating visualizations...")
        self.plot_missing_values_before(before_df)
        self.plot_missing_values_after(after_missing_df)
        self.plot_outliers_before(before_outlier_df)
        self.plot_outliers_after(after_outlier_df)
        self.plot_memory_comparison(before_memory_kb, after_memory_kb)
        self.plot_column_distribution(before_df)
        self.plot_cardinality(before_df)
        print("Visualizations saved to reports/ directory.")

    def _plot_missing_heatmap(self, df: pd.DataFrame, output_path: Path) -> None:
        """Save a missing values heatmap for a DataFrame."""
        if df.empty:
            return
        plt.figure(figsize=(10, 5))
        sns.heatmap(df.isna(), cbar=False)
        plt.title("Missing Values Heatmap")
        plt.xlabel("Columns")
        plt.ylabel("Rows")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    def _plot_missing_bar(self, df: pd.DataFrame, output_path: Path) -> None:
        """Save a missing values bar chart for a DataFrame."""
        missing_counts = df.isna().sum().sort_values(ascending=False)
        plt.figure(figsize=(8, 4))
        if missing_counts.sum() == 0:
            plt.title("Missing Value Counts")
            plt.text(0.5, 0.5, "No missing values", ha="center", va="center")
            plt.axis("off")
        else:
            plt.bar(missing_counts.index.astype(str), missing_counts.values, color="#C44E52")
            plt.title("Missing Value Counts")
            plt.ylabel("Missing Count")
            plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    def _plot_outliers(self, df: pd.DataFrame, output_path: Path) -> None:
        """Save a boxplot for numeric columns to visualize outliers."""
        numeric_df = df.select_dtypes(include=["number"])
        if numeric_df.empty:
            print("[WARNING]")
            print("No numeric columns found for outlier plots.")
            return
        plt.figure(figsize=(10, 5))
        numeric_df.boxplot(rot=45)
        plt.title("Outlier Distribution (Boxplot)")
        plt.ylabel("Value")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
