
import pandas as pd
import pytest


@pytest.fixture
def sample_df():

    retained_charges = [
        45, 50, 48, 52, 47,
        49, 51, 46, 50, 48,
        49, 53, 47, 50, 46,
        52, 48, 49, 51, 47
    ]

    churned_charges = [
        70, 75, 72, 80, 68,
        74, 77, 71, 79, 73,
        76, 82, 69, 75, 78,
        70, 81, 74, 77, 72
    ]

    return pd.DataFrame({

        "CustomerID": range(1001, 1041),

        "Age": range(20, 60),

        "Tenure": range(1, 41),

        "MonthlyCharges": (
            retained_charges + churned_charges
        ),

        "Gender": ["Male", "Female"] * 20,

        "Churn": ["No"] * 20 + ["Yes"] * 20,

        "Contract": (
            ["Month-to-month"] * 6
            + ["One-year"] * 14
            + ["Month-to-month"] * 16
            + ["One-year"] * 4
        )

    })


@pytest.fixture
def raw_df():

    return pd.DataFrame({

        "CustomerID": [101, 102, 103, 103],

        "Age": [25, None, 35, 35],

        "Gender": ["Male", "Female", None, None],

        "MonthlyCharges": [45.5, 65.0, 80.5, 80.5],

        "Churn": ["No", "Yes", "No", "No"]

    })
