
import pandas as pd


def inspect_dataset(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame")

    # 1. Dataset dimensions
    rows, columns = df.shape

    # 2. Column names
    column_names = df.columns.tolist()

    # 3. Data types
    data_types = df.dtypes.astype(str).to_dict()

    # 4. Missing values
    missing_values = df.isnull().sum().to_dict()

    # 5. Duplicate records
    duplicate_rows = int(df.duplicated().sum())

    # 6. Numerical columns
    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    # 7. Categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Store everything in a dictionary
    inspection = {
        "total_rows": rows,
        "total_columns": columns,
        "column_names": column_names,
        "data_types": data_types,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns
    }

    return inspection
