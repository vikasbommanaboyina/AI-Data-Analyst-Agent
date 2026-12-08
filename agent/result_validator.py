
import json
import math

from numbers import Real
from functools import wraps


def validate_payload(tool_name, result):

    errors = []
    warnings = []

    # --------------------------------
    # 1. RECURSIVE NUMERICAL VALIDATION
    # --------------------------------

    def inspect_values(data, path="result"):

        if isinstance(data, dict):

            for key, value in data.items():

                current_path = f"{path}.{key}"

                inspect_values(value, current_path)

                # Validate percentages
                if (
                    key in ["percentage", "outlier_percentage"]
                    or key.endswith("_percentage")
                ):

                    if isinstance(value, Real) and not isinstance(value, bool):

                        if not 0 <= value <= 100:

                            errors.append(
                                f"{current_path}: percentage "
                                "must be between 0 and 100."
                            )

                # Validate p-values
                if key == "p_value":

                    if (
                        not isinstance(value, Real)
                        or isinstance(value, bool)
                        or not math.isfinite(float(value))
                        or not 0 <= value <= 1
                    ):

                        errors.append(
                            f"{current_path}: invalid p-value."
                        )

                # Validate significance levels
                if key in ["significance_level", "alpha"]:

                    if (
                        not isinstance(value, Real)
                        or isinstance(value, bool)
                        or not math.isfinite(float(value))
                        or not 0 < value < 1
                    ):

                        errors.append(
                            f"{current_path}: invalid significance level."
                        )

                # Validate correlations
                if key == "correlation":

                    if (
                        not isinstance(value, Real)
                        or isinstance(value, bool)
                        or not math.isfinite(float(value))
                        or not -1 <= value <= 1
                    ):

                        errors.append(
                            f"{current_path}: correlation "
                            "must be between -1 and 1."
                        )

                # Validate counts
                if key in [
                    "count",
                    "sample_size",
                    "total_rows",
                    "total_columns",
                    "observations",
                    "outlier_count"
                ]:

                    if (
                        isinstance(value, Real)
                        and not isinstance(value, bool)
                        and value < 0
                    ):

                        errors.append(
                            f"{current_path}: count cannot be negative."
                        )

                # Validate spread
                if key in [
                    "standard_deviation",
                    "std",
                    "IQR"
                ]:

                    if (
                        isinstance(value, Real)
                        and not isinstance(value, bool)
                        and (
                            not math.isfinite(float(value))
                            or value < 0
                        )
                    ):

                        errors.append(
                            f"{current_path}: invalid dispersion value."
                        )

        elif isinstance(data, list):

            for index, value in enumerate(data):

                inspect_values(
                    value,
                    f"{path}[{index}]"
                )

        elif isinstance(data, Real) and not isinstance(data, bool):

            if not math.isfinite(float(data)):

                errors.append(
                    f"{path}: non-finite numerical value."
                )


    inspect_values(result)

    # --------------------------------
    # 2. CORRELATION MATRIX VALIDATION
    # --------------------------------

    if isinstance(result, dict):

        matrix = result.get("correlation_matrix")

        if isinstance(matrix, dict):

            for column, correlations in matrix.items():

                if not isinstance(correlations, dict):
                    continue

                for other_column, value in correlations.items():

                    if value is not None:

                        if (
                            not isinstance(value, Real)
                            or isinstance(value, bool)
                            or not math.isfinite(float(value))
                            or not -1 <= value <= 1
                        ):

                            errors.append(
                                f"Invalid correlation between "
                                f"{column} and {other_column}."
                            )

        # --------------------------------
        # 3. T-TEST VALIDATION
        # --------------------------------

        if tool_name == "run_t_test":

            groups = result.get("groups", {})

            if len(groups) != 2:

                errors.append(
                    "T-test must compare exactly two groups."
                )

            for group_name, group_data in groups.items():

                sample_size = group_data.get("sample_size")

                if sample_size is not None:

                    if sample_size < 2:

                        errors.append(
                            f"Insufficient observations in {group_name}."
                        )

                    elif sample_size < 30:

                        warnings.append(
                            f"Small sample size in group {group_name}: "
                            f"{sample_size} observations."
                        )

            # Check significance consistency
            p_value = result.get("p_value")
            alpha = result.get("significance_level")
            significant = result.get("statistically_significant")

            if (
                isinstance(p_value, Real)
                and isinstance(alpha, Real)
                and isinstance(significant, bool)
                and significant != (p_value < alpha)
            ):

                errors.append(
                    "Statistical significance flag does not match "
                    "the p-value and significance level."
                )

        # --------------------------------
        # 4. CHI-SQUARE VALIDATION
        # --------------------------------

        if tool_name == "run_chi_square_test":

            if result.get("low_expected_frequency") is True:

                warnings.append(
                    "Some expected cell frequencies are below 5. "
                    "The chi-square approximation may be unreliable."
                )

            p_value = result.get("p_value")
            alpha = result.get("significance_level")
            significant = result.get("statistically_significant")

            if (
                isinstance(p_value, Real)
                and isinstance(alpha, Real)
                and isinstance(significant, bool)
                and significant != (p_value < alpha)
            ):

                errors.append(
                    "Chi-square significance flag is inconsistent."
                )

        # --------------------------------
        # 5. SMALL DATASET WARNING
        # --------------------------------

        total_rows = result.get("total_rows")

        if (
            isinstance(total_rows, int)
            and total_rows < 30
        ):

            warnings.append(
                "Dataset contains fewer than 30 records. "
                "Interpret statistical findings cautiously."
            )

    # --------------------------------
    # 6. VALIDATION SUMMARY
    # --------------------------------

    return {

        "status": (
            "invalid"
            if errors
            else "passed_with_warnings"
            if warnings
            else "passed"
        ),

        "errors": errors,

        "warnings": warnings

    }


# ====================================
# RESULT VALIDATION DECORATOR
# ====================================

def validate_result(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        response = func(*args, **kwargs)

        try:

            payload = json.loads(response)

        except (json.JSONDecodeError, TypeError):

            return response

        if not isinstance(payload, dict):
            return response

        if payload.get("status") != "success":
            return response

        result = payload.get("result")

        validation = validate_payload(
            func.__name__,
            result
        )

        payload["validation"] = validation

        if validation["status"] == "invalid":

            payload["status"] = "invalid_result"

        return json.dumps(
            payload,
            indent=2,
            default=str
        )

    return wrapper
