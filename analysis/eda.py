
import pandas as pd


def generate_eda_report(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame")

    if df.empty:
        raise ValueError("Cannot analyse an empty dataset")

    # Identify numerical and categorical columns
    numerical_df = df.select_dtypes(include="number")

    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    # --------------------------------
    # 1. Dataset Overview
    # --------------------------------

    overview = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "numerical_columns": numerical_df.columns.tolist(),
        "categorical_columns": categorical_df.columns.tolist()
    }

    # --------------------------------
    # 2. Numerical Analysis
    # --------------------------------

    numerical_summary = {}

    for column in numerical_df.columns:

        values = numerical_df[column].dropna()

        numerical_summary[column] = {
            "mean": round(float(values.mean()), 2) if not values.empty else None,
            "median": round(float(values.median()), 2) if not values.empty else None,
            "std": round(float(values.std()), 2) if len(values) > 1 else None,
            "min": round(float(values.min()), 2) if not values.empty else None,
            "max": round(float(values.max()), 2) if not values.empty else None,
            "Q1": round(float(values.quantile(0.25)), 2) if not values.empty else None,
            "Q3": round(float(values.quantile(0.75)), 2) if not values.empty else None
        }

    # --------------------------------
    # 3. Categorical Analysis
    # --------------------------------

    categorical_summary = {}

    for column in categorical_df.columns:

        values = categorical_df[column].dropna()

        frequency = values.value_counts()

        total = len(values)

        distribution = {}

        for category, count in frequency.items():

            percentage = (count / total) * 100 if total else 0

            distribution[str(category)] = {
                "count": int(count),
                "percentage": round(percentage, 2)
            }

        categorical_summary[column] = {
            "unique_values": int(values.nunique()),
            "most_frequent": str(frequency.index[0]) if not frequency.empty else None,
            "distribution": distribution
        }

    # --------------------------------
    # 4. Correlation Analysis
    # --------------------------------

    correlation_matrix = (
        numerical_df.corr()
        .round(2)
        .to_dict()
    )

    # --------------------------------
    # 5. Final Analytical Report
    # --------------------------------

    eda_report = {
        "overview": overview,
        "numerical_analysis": numerical_summary,
        "categorical_analysis": categorical_summary,
        "correlation_matrix": correlation_matrix
    }

    return eda_report
