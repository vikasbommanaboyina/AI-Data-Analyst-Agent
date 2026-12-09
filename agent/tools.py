
import json
from agent.tool_safety import safe_tool
import pandas as pd
from analysis.eda import generate_eda_report
from analysis.visualization import generate_visualizations
from agent.execution_guard import ExecutionGuard
from analysis.advanced_analytics import (
    compare_groups as compare_groups_by_category,
    detect_outliers_iqr,
    perform_t_test,
    perform_chi_square_test,
    analyze_correlations,
    generate_analytical_insights
)
from agent.result_validator import validate_result



def create_data_tools(
    df,
    execution_guard=None,
    output_dir="reports/visualizations"
):

    if execution_guard is None:
        execution_guard = ExecutionGuard()

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a Pandas DataFrame")

    # --------------------------------
    # TOOL 1: Dataset Overview
    # --------------------------------

    def get_dataset_overview() -> str:
        """
        Get the overall structure and quality of the dataset.

        Returns row count, column count, column names,
        data types, missing values and duplicate count.
        """

        print("\n[TOOL EXECUTED] get_dataset_overview")

        numerical_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        report = {
            "total_rows": int(len(df)),
            "total_columns": int(len(df.columns)),
            "column_names": df.columns.tolist(),
            "data_types": {
                col: str(dtype)
                for col, dtype in df.dtypes.items()
            },
            "missing_values": {
                col: int(count)
                for col, count in df.isnull().sum().items()
            },
            "duplicate_rows": int(df.duplicated().sum()),
            "numerical_columns": numerical_columns,
            "categorical_columns": categorical_columns
        }

        return json.dumps(report, indent=2)


    # --------------------------------
    # TOOL 2: Numerical Summary
    # --------------------------------

    def get_numerical_summary(column: str) -> str:
        """
        Calculate descriptive statistics for a numerical column.

        Args:
            column: Exact name of the numerical column.
        """

        print(f"\n[TOOL EXECUTED] get_numerical_summary({column})")

        if column not in df.columns:
            return json.dumps({"error": f"Column '{column}' not found"})

        if not pd.api.types.is_numeric_dtype(df[column]):
            return json.dumps({"error": f"'{column}' is not numerical"})

        values = df[column].dropna()

        if values.empty:
            return json.dumps({"error": "Column contains no valid values"})

        def safe_number(value):
            if pd.isna(value):
                return None

            return round(float(value), 2)

        report = {
            "column": column,
            "count": int(values.count()),
            "mean": safe_number(values.mean()),
            "median": safe_number(values.median()),
            "standard_deviation": safe_number(values.std()),
            "minimum": safe_number(values.min()),
            "maximum": safe_number(values.max()),
            "Q1": safe_number(values.quantile(0.25)),
            "Q3": safe_number(values.quantile(0.75))
        }

        return json.dumps(report, indent=2)


    # --------------------------------
    # TOOL 3: Categorical Distribution
    # --------------------------------

    def get_categorical_distribution(column: str) -> str:
        """
        Calculate category frequencies and percentages.

        Args:
            column: Exact name of the categorical column.
        """

        print(f"\n[TOOL EXECUTED] get_categorical_distribution({column})")

        if column not in df.columns:
            return json.dumps({"error": f"Column '{column}' not found"})

        if not (
            pd.api.types.is_object_dtype(df[column])
            or isinstance(df[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(df[column])
        ):
            return json.dumps({"error": f"'{column}' is not categorical"})

        values = df[column].dropna().astype(str)

        if values.empty:
            return json.dumps({"error": "No valid category values"})

        counts = values.value_counts()

        total = len(values)

        distribution = {}

        for category, count in counts.items():

            distribution[category] = {
                "count": int(count),
                "percentage": round(
                    (count / total) * 100, 2
                )
            }

        report = {
            "column": column,
            "total_records": total,
            "distribution": distribution
        }

        return json.dumps(report, indent=2)
    
    # --------------------------------
    # TOOL 4: Complete EDA Report
    # --------------------------------

    def get_eda_report() -> str:
        """
        Generate a comprehensive exploratory
        data analysis report.

        Includes dataset overview, numerical
        statistics, categorical distributions
        and correlation analysis.
        """

        print("\n[TOOL EXECUTED] get_eda_report")

        report = generate_eda_report(df)

        return json.dumps(report, indent=2, default=str)


    # --------------------------------
    # TOOL 5: Generate Visualizations
    # --------------------------------


    def create_visualizations(max_categories: int = 10) -> str:

        """
        Generate suitable visualizations
        for the current dataset.
        """

        print("\n[TOOL EXECUTED] create_visualizations")

        charts = generate_visualizations(
            df,
            output_dir=output_dir,
            max_categories=max_categories
        )

        result = {
            "total_charts": len(charts),
            "charts": charts,
            "output_directory": output_dir
        }

        return json.dumps(result, indent=2)

    # --------------------------------
    # TOOL 6: GROUP-WISE ANALYSIS
    # --------------------------------

    def compare_groups(
        metric_column: str,
        group_column: str
    ) -> str:
        """
        Compare a numerical metric across categories.

        Args:
            metric_column: Numerical column to analyse.
            group_column: Column used to create groups.
        """

        print("\n[TOOL EXECUTED] compare_groups")

        result = compare_groups_by_category(
            df,
            metric_column,
            group_column
        )

        return json.dumps(result, indent=2)


    # --------------------------------
    # TOOL 7: OUTLIER DETECTION
    # --------------------------------

    def detect_outliers(column: str) -> str:
        """
        Detect potential outliers using the IQR method.

        Args:
            column: Numerical column to examine.
        """

        print("\n[TOOL EXECUTED] detect_outliers")

        result = detect_outliers_iqr(df, column)

        return json.dumps(result, indent=2)


    # --------------------------------
    # TOOL 8: HYPOTHESIS T-TEST
    # --------------------------------

    def run_t_test(
        metric_column: str,
        group_column: str
    ) -> str:
        """
        Compare means between two independent groups
        using Welch's t-test.

        Args:
            metric_column: Numerical column.
            group_column: Column containing exactly two groups.
        """

        print("\n[TOOL EXECUTED] run_t_test")

        result = perform_t_test(
            df,
            metric_column,
            group_column
        )

        return json.dumps(result, indent=2)


    # --------------------------------
    # TOOL 9: CHI-SQUARE TEST
    # --------------------------------

    def run_chi_square_test(
        column1: str,
        column2: str
    ) -> str:
        """
        Test association between two categorical columns.

        Args:
            column1: First categorical variable.
            column2: Second categorical variable.
        """

        print("\n[TOOL EXECUTED] run_chi_square_test")

        result = perform_chi_square_test(
            df,
            column1,
            column2
        )

        return json.dumps(result, indent=2)



    # --------------------------------
    # TOOL 10: CORRELATION ANALYSIS
    # --------------------------------

    def get_correlation_analysis(
        method: str = "spearman",
        threshold: float = 0.7,
        exclude_columns: list[str] = None
    ) -> str:
        """
        Analyse correlations between numerical features.

        Use CustomerID or other identifier columns
        in exclude_columns when appropriate.

        Args:
            method: pearson or spearman.
            threshold: Minimum absolute correlation.
            exclude_columns: Numerical columns to exclude.
        """

        print("\n[TOOL EXECUTED] get_correlation_analysis")

        result = analyze_correlations(
            df,
            method=method,
            threshold=threshold,
            exclude_columns=exclude_columns
        )

        return json.dumps(result, indent=2)


    # --------------------------------
    # TOOL 11: ANALYTICAL INSIGHTS
    # --------------------------------

    def get_analytical_insights() -> str:
        """
        Identify data quality problems, category
        concentration and strong numerical relationships.

        Returns structured analytical observations.
        """

        print("\n[TOOL EXECUTED] get_analytical_insights")

        result = generate_analytical_insights(df)

        return json.dumps(result, indent=2)


    # Give all tools to Gemini

    tools = [
    get_dataset_overview,
    get_numerical_summary,
    get_categorical_distribution,
    get_eda_report,
    create_visualizations,
    compare_groups,
    detect_outliers,
    run_t_test,
    run_chi_square_test,
    get_correlation_analysis,
    get_analytical_insights
    ]


    return [
    execution_guard.protect(
        validate_result(
            safe_tool(tool)
        )
    )
    for tool in tools
    ]