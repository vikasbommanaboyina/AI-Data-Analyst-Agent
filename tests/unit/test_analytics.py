
from analysis.advanced_analytics import (
    compare_groups,
    detect_outliers_iqr,
    perform_t_test,
    perform_chi_square_test,
    analyze_correlations,
    generate_analytical_insights
)

import pandas as pd


def test_group_comparison(sample_df):

    result = compare_groups(
        sample_df,
        "MonthlyCharges",
        "Churn"
    )

    assert len(result) == 2

    assert result[0]["count"] == 20

    assert result[0]["mean"] == 49.5


def test_outlier_detection():

    df = pd.DataFrame({
        "Salary": [10, 11, 12, 13, 14, 100]
    })

    result = detect_outliers_iqr(
        df,
        "Salary"
    )

    assert result["outlier_count"] == 1


def test_welch_t_test(sample_df):

    result = perform_t_test(
        sample_df,
        "MonthlyCharges",
        "Churn"
    )

    assert 0 <= result["p_value"] <= 1

    assert result["statistically_significant"] is True


def test_chi_square(sample_df):

    result = perform_chi_square_test(
        sample_df,
        "Contract",
        "Churn"
    )

    assert 0 <= result["p_value"] <= 1

    assert result["observations"] == 40


def test_correlation_analysis(sample_df):

    result = analyze_correlations(
        sample_df,
        method="spearman",
        exclude_columns=["CustomerID"]
    )

    assert "CustomerID" not in result["columns_analysed"]

    assert result["correlation_matrix"]["Age"]["Tenure"] == 1.0


def test_analytical_insights(sample_df):

    result = generate_analytical_insights(sample_df)

    assert "insights" in result

    assert result["total_insights"] >= 0
