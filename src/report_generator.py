"""Automated preprocessing summary report generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .preprocessing.encoder import CategoricalEncoder
from .preprocessing.memory_optimizer import MemoryOptimizer
from .preprocessing.missing_handler import MissingValueHandler
from .preprocessing.outlier_handler import OutlierHandler


@dataclass
class ReportGenerator:
    """Generate and persist preprocessing summary reports."""

    reports_dir: Path = Path("reports")

    def __post_init__(self) -> None:
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def collect_pipeline_statistics(
        self,
        before_df: pd.DataFrame,
        after_missing_df: pd.DataFrame,
        after_outlier_df: pd.DataFrame,
        after_encoding_df: pd.DataFrame,
        after_memory_df: pd.DataFrame,
        missing_handler: MissingValueHandler,
        outlier_handler: OutlierHandler,
        encoder: CategoricalEncoder,
        memory_optimizer: MemoryOptimizer,
    ) -> Dict[str, object]:
        """Collect key preprocessing statistics for reporting."""
        missing_before = missing_handler.get_missing_summary(before_df)
        missing_after = missing_handler.get_missing_summary(after_missing_df)

        if outlier_handler.method.lower() == "zscore":
            outliers_before = outlier_handler.detect_outliers_zscore(after_missing_df)
            outliers_after = outlier_handler.detect_outliers_zscore(after_outlier_df)
        else:
            outliers_before = outlier_handler.detect_outliers_iqr(after_missing_df)
            outliers_after = outlier_handler.detect_outliers_iqr(after_outlier_df)
        memory_before = memory_optimizer.get_memory_usage(after_encoding_df)
        memory_after = memory_optimizer.get_memory_usage(after_memory_df)
        memory_reduction = (
            0
            if memory_before == 0
            else (memory_before - memory_after) / memory_before * 100
        )

        return {
            "rows_before": int(before_df.shape[0]),
            "columns_before": int(before_df.shape[1]),
            "rows_after": int(after_memory_df.shape[0]),
            "columns_after": int(after_memory_df.shape[1]),
            "memory_before": memory_before,
            "memory_after": memory_after,
            "memory_reduction": memory_reduction,
            "missing_before": missing_before,
            "missing_after": missing_after,
            "outliers_before": outliers_before,
            "outliers_after": outliers_after,
            "low_cardinality": encoder.low_cardinality_columns,
            "high_cardinality": encoder.high_cardinality_columns,
            "encoding_columns_before": before_df.shape[1],
            "encoding_columns_after": after_encoding_df.shape[1],
            "numeric_strategy": missing_handler.numeric_strategy,
            "categorical_strategy": missing_handler.categorical_strategy,
            "outlier_method": outlier_handler.method,
            "outlier_treatment": outlier_handler.treatment,
        }

    def generate_summary_report(
        self,
        stats: Dict[str, object],
    ) -> str:
        """Generate the report text from collected stats."""
        lines: List[str] = []
        lines.append("=" * 32)
        lines.append("PREPROCESSING SUMMARY REPORT")
        lines.append("=" * 32)
        lines.append("")
        lines.append("Dataset Information:")
        lines.append(f"- Rows: {stats['rows_before']}")
        lines.append(f"- Columns: {stats['columns_before']}")
        lines.append(f"- Dataset memory usage: {stats['memory_before']:.2f} KB")
        lines.append("")
        lines.append("-" * 32)
        lines.append("MISSING VALUE HANDLING")
        lines.append("-" * 32)
        lines.append(f"Strategy Used:")
        lines.append(f"- Numeric strategy: {stats['numeric_strategy']}")
        lines.append(f"- Categorical strategy: {stats['categorical_strategy']}")
        lines.append("")
        lines.append("Missing Values Before:")
        lines.extend(self._format_series(stats["missing_before"]))
        lines.append("")
        lines.append("Missing Values After:")
        lines.extend(self._format_series(stats["missing_after"]))
        lines.append("")
        lines.append("-" * 32)
        lines.append("OUTLIER HANDLING")
        lines.append("-" * 32)
        lines.append(f"Method Used: {str(stats['outlier_method']).upper()}")
        lines.append(f"Treatment Strategy: {stats['outlier_treatment']}")
        lines.append("")
        lines.append("Outliers Detected:")
        lines.extend(self._format_dict(stats["outliers_before"]))
        lines.append("")
        lines.append("Outliers After Treatment:")
        lines.extend(self._format_dict(stats["outliers_after"]))
        lines.append("")
        lines.append("-" * 32)
        lines.append("ENCODING SUMMARY")
        lines.append("-" * 32)
        lines.append("Low Cardinality Columns:")
        lines.extend(self._format_list(stats["low_cardinality"], "OneHotEncoding"))
        lines.append("")
        lines.append("High Cardinality Columns:")
        lines.extend(self._format_list(stats["high_cardinality"], "TargetEncoding"))
        lines.append("")
        lines.append(f"Original Columns: {stats['encoding_columns_before']}")
        lines.append(f"Encoded Columns: {stats['encoding_columns_after']}")
        lines.append("")
        lines.append("-" * 32)
        lines.append("MEMORY OPTIMIZATION")
        lines.append("-" * 32)
        lines.append(f"Initial Memory Usage: {stats['memory_before']:.2f} KB")
        lines.append(f"Optimized Memory Usage: {stats['memory_after']:.2f} KB")
        lines.append(f"Memory Reduction: {stats['memory_reduction']:.2f}%")
        lines.append("")
        lines.append("-" * 32)
        lines.append("FINAL DATASET SUMMARY")
        lines.append("-" * 32)
        lines.append(f"Final Shape:")
        lines.append(f"Rows: {stats['rows_after']}")
        lines.append(f"Columns: {stats['columns_after']}")
        lines.append("")
        lines.append("Pipeline Execution:")
        lines.append("SUCCESSFUL")
        lines.append("")
        lines.append("=" * 32)
        lines.append("END OF REPORT")
        lines.append("=" * 32)
        return "\n".join(lines)

    def save_report(self, report_text: str) -> Path:
        """Save the summary report to reports/preprocessing_summary.txt."""
        output_path = self.reports_dir / "preprocessing_summary.txt"
        output_path.write_text(report_text, encoding="utf-8")
        return output_path

    @staticmethod
    def _format_series(series: pd.Series) -> List[str]:
        if series.empty or series.sum() == 0:
            return ["No missing values found."]
        return [f"{index} -> {int(value)} missing" for index, value in series.items()]

    @staticmethod
    def _format_dict(data: Dict[str, int]) -> List[str]:
        if not data or sum(data.values()) == 0:
            return ["No outliers detected."]
        return [f"{key} -> {value} outliers" for key, value in data.items() if value > 0]

    @staticmethod
    def _format_list(items: List[str], label: str) -> List[str]:
        if not items:
            return ["None"]
        return [f"{item} -> {label}" for item in items]
