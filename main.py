"""Entry point for running the preprocessing pipeline (Phase 6)."""

from pathlib import Path

from src.analyzer import DataAnalyzer
from src.data_loader import DataLoader
from src.pipeline_builder import AutoPreprocessor
from src.report_generator import ReportGenerator
from src.utils import load_config
from src.visualization import PreprocessingVisualizer


def main() -> None:
    """Load the dataset, validate it, and run preprocessing steps."""
    config = load_config("config/config.json")
    dataset_path = Path(config.get("data_file", "data/raw/creditcard.csv"))

    loader = DataLoader()
    analyzer = DataAnalyzer()
    target_column = str(config.get("target_column", "")) or None
    processor = AutoPreprocessor(config_path="config/config.json")
    reports_dir = Path(config.get("reports_dir", "reports"))
    visualizer = PreprocessingVisualizer(reports_dir=reports_dir)
    report_generator = ReportGenerator(reports_dir=reports_dir)

    try:
        df = loader.load_csv(dataset_path)
        loader.validate_dataset(df)
        loader.get_basic_info(df)
        analyzer.generate_full_report(df)

        numeric_count = len(df.select_dtypes(include=["number"]).columns)
        categorical_count = len(df.select_dtypes(exclude=["number"]).columns)
        if categorical_count == 0:
            print("Mostly numerical dataset detected.")
            print("No categorical columns found.")
            print("Skipping encoding safely.")

        processed_df = processor.fit_transform(df, target_column=target_column)

        processed_dir = Path("data/processed")
        processed_dir.mkdir(parents=True, exist_ok=True)
        processed_name = f"processed_{dataset_path.stem}.csv"
        processed_path = processed_dir / processed_name
        try:
            processed_df.to_csv(processed_path, index=False)
            print("=" * 32)
            print("DATASET EXPORT")
            print("=" * 32)
            print("Processed dataset saved successfully:")
            print(processed_path)
            print(f"Rows Saved: {processed_df.shape[0]}")
            print(f"Columns Saved: {processed_df.shape[1]}")
            print("=" * 32)
            print("EXPORT COMPLETED")
            print("=" * 32)
        except OSError as exc:
            print(f"Failed to save processed dataset: {exc}")

        if (
            processor.data_before is not None
            and processor.data_after_missing is not None
            and processor.data_after_outlier is not None
            and processor.data_after_encoding is not None
            and processor.data_after_memory is not None
        ):
            visualizer.save_all_visualizations(
                before_df=processor.data_before,
                after_missing_df=processor.data_after_missing,
                before_outlier_df=processor.data_after_missing,
                after_outlier_df=processor.data_after_outlier,
                before_memory_kb=processor._last_memory_before or 0.0,
                after_memory_kb=processor._last_memory_after or 0.0,
            )

            stats = report_generator.collect_pipeline_statistics(
                before_df=processor.data_before,
                after_missing_df=processor.data_after_missing,
                after_outlier_df=processor.data_after_outlier,
                after_encoding_df=processor.data_after_encoding,
                after_memory_df=processor.data_after_memory,
                missing_handler=processor.missing_handler,
                outlier_handler=processor.outlier_handler,
                encoder=processor.encoder,
                memory_optimizer=processor.memory_optimizer,
            )
            report_text = report_generator.generate_summary_report(stats)
            report_path = report_generator.save_report(report_text)
            print("Report saved successfully:")
            print(report_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
    except Exception as exc:
        print(f"Unexpected error: {exc}")


if __name__ == "__main__":
    main()
