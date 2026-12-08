
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def generate_visualizations(
    df,
    output_dir="reports/visualizations",
    max_categories=10
):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame")

    if df.empty:
        raise ValueError("Cannot visualize an empty dataset")

    if max_categories < 1:
        raise ValueError("max_categories must be positive")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    generated_charts = []

    # Identify column types
    numerical_df = df.select_dtypes(include="number")

    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    # --------------------------------
    # 1. Numerical Visualizations
    # --------------------------------

    for column in numerical_df.columns:

        values = numerical_df[column].dropna()

        if values.nunique() < 2:
            continue

        plt.figure(figsize=(8, 5))

        sns.histplot(
            x=values,
            bins="auto"
        )

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")

        plt.tight_layout()

        filename = re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            str(column)
        )

        file_path = output_path / f"{filename}_histogram.png"

        plt.savefig(file_path, dpi=150)
        plt.close()

        generated_charts.append({
            "chart_type": "histogram",
            "column": str(column),
            "file_path": str(file_path)
        })

    # --------------------------------
    # 2. Categorical Visualizations
    # --------------------------------

    for column in categorical_df.columns:

        values = categorical_df[column].dropna().astype(str)

        frequency = values.value_counts().head(max_categories)

        if frequency.empty:
            continue

        plt.figure(figsize=(8, 5))

        sns.barplot(
            x=frequency.index,
            y=frequency.values
        )

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Count")

        plt.xticks(rotation=45, ha="right")

        plt.tight_layout()

        filename = re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            str(column)
        )

        file_path = output_path / f"{filename}_bar_chart.png"

        plt.savefig(file_path, dpi=150)
        plt.close()

        generated_charts.append({
            "chart_type": "bar_chart",
            "column": str(column),
            "file_path": str(file_path)
        })

    # --------------------------------
    # 3. Correlation Heatmap
    # --------------------------------

    if numerical_df.shape[1] >= 2:

        correlation = numerical_df.corr()

        if correlation.notna().any().any():

            plt.figure(figsize=(9, 6))

            sns.heatmap(
                correlation,
                annot=True,
                cmap="coolwarm",
                center=0,
                fmt=".2f",
                vmin=-1,
                vmax=1
            )

            plt.title("Correlation Heatmap")

            plt.tight_layout()

            file_path = output_path / "correlation_heatmap.png"

            plt.savefig(file_path, dpi=150)
            plt.close()

            generated_charts.append({
                "chart_type": "correlation_heatmap",
                "file_path": str(file_path)
            })

    return generated_charts
