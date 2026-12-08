
import pandas as pd
import pytest

from analysis.data_loader import load_dataset
from analysis.data_cleaner import clean_dataset


def test_dataset_loading(tmp_path, sample_df):

    file_path = tmp_path / "customers.csv"

    sample_df.to_csv(file_path, index=False)

    loaded_df = load_dataset(file_path)

    assert isinstance(loaded_df, pd.DataFrame)

    assert loaded_df.shape == sample_df.shape


def test_dataset_cleaning(raw_df):

    original_df = raw_df.copy(deep=True)

    cleaned_df, report = clean_dataset(
        raw_df,
        missing_strategy="median_mode"
    )

    # Original data must remain unchanged
    pd.testing.assert_frame_equal(
        raw_df,
        original_df
    )

    # Verify cleaning
    assert cleaned_df.isnull().sum().sum() == 0

    assert cleaned_df.duplicated().sum() == 0

    assert report["duplicates_removed"] == 1

    assert report["initial_rows"] == 4

    assert report["final_rows"] == 3


def test_invalid_file_path():

    with pytest.raises(FileNotFoundError):

        load_dataset("missing_dataset.csv")
