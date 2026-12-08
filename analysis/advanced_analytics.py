
import pandas as pd
import numpy as np
from scipy.stats import ttest_ind, chi2_contingency



def perform_t_test(
    df,
    metric_column,
    group_column,
    alpha=0.05
):

    # Validate inputs
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1")

    if metric_column not in df.columns:
        raise ValueError("Metric column not found")

    if group_column not in df.columns:
        raise ValueError("Group column not found")

    if not pd.api.types.is_numeric_dtype(df[metric_column]):
        raise TypeError("Metric must be numerical")

    # Remove incomplete observations
    valid_df = df[[metric_column, group_column]].dropna()

    groups = valid_df[group_column].unique()

    if len(groups) != 2:
        raise ValueError("Exactly two groups are required")

    # Extract values from each group
    group1 = pd.to_numeric(
        valid_df.loc[
            valid_df[group_column] == groups[0],
            metric_column
        ],
        errors="coerce"
    ).dropna()

    group2 = pd.to_numeric(
        valid_df.loc[
            valid_df[group_column] == groups[1],
            metric_column
        ],
        errors="coerce"
    ).dropna()

    group1 = group1[np.isfinite(group1)]
    group2 = group2[np.isfinite(group2)]

    if len(group1) < 2 or len(group2) < 2:
        raise ValueError("Each group needs at least 2 valid observations")

    # Welch's independent samples t-test
    test_result = ttest_ind(
        group1,
        group2,
        equal_var=False,
        alternative="two-sided"
    )

    statistic = float(test_result.statistic)
    p_value = float(test_result.pvalue)

    if not np.isfinite(p_value):
        raise ValueError("Test could not produce a valid p-value")

    # Interpret results
    significant = p_value < alpha

    if significant:
        interpretation = (
            "Evidence of a statistically significant "
            "difference between the group means."
        )
    else:
        interpretation = (
            "Insufficient evidence to conclude that "
            "the group means differ."
        )

    return {
        "test": "Welch's independent samples t-test",
        "metric": metric_column,
        "grouping_column": group_column,
        "groups": {
            str(groups[0]): {
                "sample_size": len(group1),
                "mean": round(float(group1.mean()), 2)
            },
            str(groups[1]): {
                "sample_size": len(group2),
                "mean": round(float(group2.mean()), 2)
            }
        },
        "t_statistic": round(statistic, 4),
        "p_value": p_value,
        "significance_level": alpha,
        "statistically_significant": significant,
        "interpretation": interpretation,
        "method": "Welch's test; unequal variances allowed"
    }



def perform_chi_square_test(
    df,
    column1,
    column2,
    alpha=0.05
):

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1")

    if column1 not in df.columns:
        raise ValueError("First column not found")

    if column2 not in df.columns:
        raise ValueError("Second column not found")

    # Remove missing observations
    valid_df = df[[column1, column2]].dropna()

    # Create contingency table
    contingency_table = pd.crosstab(
        valid_df[column1],
        valid_df[column2]
    )

    if (
        contingency_table.shape[0] < 2
        or contingency_table.shape[1] < 2
    ):
        raise ValueError(
            "Both columns must contain at least two categories"
        )

    # Perform chi-square test
    chi2, p_value, dof, expected = chi2_contingency(
        contingency_table,
        correction=False
    )

    # Check expected frequencies
    low_expected_frequency = bool((expected < 5).any())

    significant = p_value < alpha

    if significant:
        interpretation = (
            "Evidence of an association between the two "
            "categorical variables."
        )
    else:
        interpretation = (
            "Insufficient evidence of an association "
            "between the two categorical variables."
        )

    if low_expected_frequency:
        interpretation += (
            " Warning: At least one expected cell frequency "
            "is below 5. The chi-square approximation may "
            "be unreliable."
        )

    return {
        "test": "Chi-square test of independence",
        "columns": [column1, column2],
        "observations": int(contingency_table.values.sum()),
        "contingency_table": {
            str(index): {
                str(col): int(value)
                for col, value in row.items()
            }
            for index, row in contingency_table.iterrows()
        },
        "chi_square_statistic": round(float(chi2), 4),
        "p_value": float(p_value),
        "degrees_of_freedom": int(dof),
        "significance_level": alpha,
        "statistically_significant": bool(significant),
        "low_expected_frequency": low_expected_frequency,
        "interpretation": interpretation
    }



def compare_groups(df, metric_column, group_column):

    # Validate columns
    if metric_column not in df.columns:
        raise ValueError(f"{metric_column} not found")

    if group_column not in df.columns:
        raise ValueError(f"{group_column} not found")

    # Validate numerical metric
    if not pd.api.types.is_numeric_dtype(df[metric_column]):
        raise TypeError("Metric column must be numerical")

    # Group the dataset
    grouped = df.groupby(
        group_column,
        dropna=False,
        sort=False
    )[metric_column]

    results = []

    for group_name, values in grouped:

        values = values.dropna()

        result = {
            "group": (
                str(group_name)
                if pd.notna(group_name)
                else "<missing>"
            ),
            "count": int(values.count()),
            "mean": (
                round(float(values.mean()), 2)
                if not values.empty else None
            ),
            "median": (
                round(float(values.median()), 2)
                if not values.empty else None
            ),
            "standard_deviation": (
                round(float(values.std()), 2)
                if len(values) > 1 else None
            )
        }

        results.append(result)

    return results


# --------------------------------
# OUTLIER DETECTION USING IQR
# --------------------------------

def detect_outliers_iqr(df, column):

    if column not in df.columns:
        raise ValueError(f"{column} not found")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise TypeError("Column must be numerical")

    # Convert values to numeric representation
    values = pd.to_numeric(df[column], errors="coerce")

    # Exclude missing and infinite values
    numeric_array = values.to_numpy(
        dtype="float64",
        na_value=np.nan
    )

    finite_mask = np.isfinite(numeric_array)
    valid_values = numeric_array[finite_mask]

    if len(valid_values) < 2:
        raise ValueError("Insufficient valid observations")

    # Calculate quartiles
    q1 = np.percentile(valid_values, 25)
    q3 = np.percentile(valid_values, 75)

    # Calculate IQR
    iqr = q3 - q1

    # Calculate boundaries
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Identify outliers
    outlier_positions = np.flatnonzero(
        finite_mask &
        (
            (numeric_array < lower_bound) |
            (numeric_array > upper_bound)
        )
    )

    outliers = []

    for position in outlier_positions:

        outliers.append({
            "row_position": int(position),
            "index": str(df.index[position]),
            "value": float(numeric_array[position])
        })

    report = {
        "column": column,
        "observations": len(valid_values),
        "Q1": round(float(q1), 2),
        "Q3": round(float(q3), 2),
        "IQR": round(float(iqr), 2),
        "lower_bound": round(float(lower_bound), 2),
        "upper_bound": round(float(upper_bound), 2),
        "outlier_count": len(outliers),
        "outlier_percentage": round(
            len(outliers) / len(valid_values) * 100, 2
        ),
        "outliers": outliers
    }

    

    return report


def analyze_correlations(
    df,
    method="spearman",
    threshold=0.7,
    exclude_columns=None
):

    # Validate inputs
    if method not in ["pearson", "spearman"]:
        raise ValueError("Method must be pearson or spearman")

    if not 0 < threshold <= 1:
        raise ValueError("Threshold must be greater than 0 and at most 1")

    if exclude_columns is None:
        exclude_columns = []

    if not isinstance(exclude_columns, list):
        raise TypeError("exclude_columns must be a list")

    missing_columns = [
        col for col in exclude_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Unknown columns: {missing_columns}")

    # Select numerical columns
    numerical_df = df.select_dtypes(
        include="number"
    ).copy()

    # Exclude specified columns
    numerical_df = numerical_df.drop(
        columns=exclude_columns,
        errors="ignore"
    )

    # Replace infinite values
    numerical_df = numerical_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove constant or single-valued columns
    original_columns = numerical_df.columns.tolist()

    numerical_df = numerical_df.loc[
        :,
        numerical_df.nunique(dropna=True) > 1
    ]

    excluded_constant_columns = [
        col for col in original_columns
        if col not in numerical_df.columns
    ]

    if numerical_df.shape[1] < 2:
        raise ValueError(
            "At least two varying numerical columns are required"
        )

    # Calculate correlation matrix
    correlation_matrix = numerical_df.corr(
        method=method,
        min_periods=5
    )

    # Identify strong correlation pairs
    strong_pairs = []

    for i in range(len(correlation_matrix.columns)):

        for j in range(i + 1, len(correlation_matrix.columns)):

            column1 = correlation_matrix.columns[i]
            column2 = correlation_matrix.columns[j]

            correlation = correlation_matrix.loc[
                column1, column2
            ]

            if pd.isna(correlation):
                continue

            if abs(correlation) >= threshold:

                strength = (
                    "Very strong"
                    if abs(correlation) >= 0.90
                    else "Strong"
                )

                direction = (
                    "Positive"
                    if correlation > 0
                    else "Negative"
                )

                strong_pairs.append({
                    "feature_1": column1,
                    "feature_2": column2,
                    "correlation": round(float(correlation), 4),
                    "strength": strength,
                    "direction": direction
                })

    strong_pairs.sort(
        key=lambda item: abs(item["correlation"]),
        reverse=True
    )

    # Convert matrix into JSON-friendly dictionary
    matrix_report = {}

    for column in correlation_matrix.columns:

        matrix_report[column] = {}

        for other_column in correlation_matrix.columns:

            value = correlation_matrix.loc[
                column, other_column
            ]

            matrix_report[column][other_column] = (
                round(float(value), 4)
                if pd.notna(value)
                else None
            )

    return {
        "method": method,
        "threshold": threshold,
        "columns_analysed": numerical_df.columns.tolist(),
        "excluded_constant_columns": excluded_constant_columns,
        "correlation_matrix": matrix_report,
        "strong_correlation_pairs": strong_pairs,
        "interpretation_note": (
            "Correlation indicates association, not causation. "
            "Each pair uses available observations for that pair."
        )
    }


def generate_analytical_insights(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a Pandas DataFrame")

    if df.empty:
        raise ValueError("Dataset cannot be empty")

    insights = []

    total_rows = len(df)

    # --------------------------------
    # 1. Dataset quality insights
    # --------------------------------

    missing_counts = df.isnull().sum()

    for column, count in missing_counts.items():

        percentage = (count / total_rows) * 100

        if count > 0:

            insights.append({
                "type": "data_quality",
                "column": str(column),
                "finding": (
                    f"{percentage:.2f}% of records "
                    f"have missing values in {column}."
                ),
                "evidence": {
                    "missing_count": int(count),
                    "missing_percentage": round(
                        float(percentage), 2
                    )
                }
            })

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:

        insights.append({
            "type": "data_quality",
            "finding": (
                f"The dataset contains {duplicate_count} "
                "duplicate records."
            )
        })

    # --------------------------------
    # 2. Categorical distribution insights
    # --------------------------------

    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    for column in categorical_df.columns:

        values = categorical_df[column].dropna()

        if values.empty:
            continue

        distribution = values.value_counts(normalize=True)

        dominant_category = distribution.idxmax()

        dominant_percentage = (
            distribution.max() * 100
        )

        if dominant_percentage >= 80:

            insights.append({
                "type": "category_concentration",
                "column": str(column),
                "finding": (
                    f"{dominant_category} represents "
                    f"{dominant_percentage:.2f}% of "
                    f"the non-missing {column} records."
                ),
                "evidence": {
                    "category": str(dominant_category),
                    "percentage": round(
                        float(dominant_percentage), 2
                    )
                }
            })

    # --------------------------------
    # 3. Numerical correlation insights
    # --------------------------------

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    if len(numerical_columns) >= 2:

        try:

            correlation_report = analyze_correlations(
                df,
                method="spearman",
                threshold=0.7
            )

            for pair in correlation_report[
                "strong_correlation_pairs"
            ]:

                insights.append({
                    "type": "feature_relationship",
                    "finding": (
                        f"{pair['feature_1']} and "
                        f"{pair['feature_2']} have a "
                        f"{pair['strength'].lower()} "
                        f"{pair['direction'].lower()} "
                        "rank correlation."
                    ),
                    "evidence": pair,
                    "caveat": (
                        "This association does not establish causation."
                    )
                })

        except ValueError:
            pass

    # --------------------------------
    # 4. Final insights report
    # --------------------------------

    return {
        "dataset_rows": total_rows,
        "dataset_columns": len(df.columns),
        "total_insights": len(insights),
        "insights": insights
    }

