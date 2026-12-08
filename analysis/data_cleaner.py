
import pandas as pd


def clean_dataset(df, missing_strategy="median_mode"):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame")

    if missing_strategy not in ["median_mode", "drop_rows", "none"]:
        raise ValueError("Invalid missing-value strategy")

    # Preserve the original dataset
    cleaned_df = df.copy()

    # Record the initial state
    initial_rows = len(cleaned_df)
    initial_duplicates = int(cleaned_df.duplicated().sum())
    initial_missing = int(cleaned_df.isnull().sum().sum())

    # Step 1: Remove duplicate records
    cleaned_df = cleaned_df.drop_duplicates()

    # Step 2: Handle missing values
    if missing_strategy == "drop_rows":

        cleaned_df = cleaned_df.dropna()

    elif missing_strategy == "median_mode":

        numerical_columns = cleaned_df.select_dtypes(
            include="number"
        ).columns

        categorical_columns = cleaned_df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns

        for column in numerical_columns:

            median_value = cleaned_df[column].median()

            if pd.notna(median_value):
                cleaned_df[column] = cleaned_df[column].fillna(
                    median_value
                )

        for column in categorical_columns:

            mode_values = cleaned_df[column].mode()

            if not mode_values.empty:
                cleaned_df[column] = cleaned_df[column].fillna(
                    mode_values[0]
                )

    # Step 3: Create cleaning report
    cleaning_report = {
        "initial_rows": initial_rows,
        "final_rows": len(cleaned_df),
        "duplicates_removed": initial_duplicates,
        "missing_values_before": initial_missing,
        "missing_values_after": int(cleaned_df.isnull().sum().sum()),
        "rows_removed": initial_rows - len(cleaned_df)
    }

    return cleaned_df, cleaning_report
