
import re


# Map analytical intentions to available tools

TOOL_RULES = {

    "get_dataset_overview": [
        r"\boverview\b",
        r"\bstructure\b",
        r"\bcolumn names\b",
        r"\bmissing values\b",
        r"\bduplicates\b",
        r"\bnumber of rows\b",
        r"\bnumber of columns\b"
    ],

    "get_numerical_summary": [
        r"\baverage\b",
        r"\bmean\b",
        r"\bmedian\b",
        r"\bstandard deviation\b",
        r"\bminimum\b",
        r"\bmaximum\b",
        r"\bquartile\b"
    ],

    "get_categorical_distribution": [
        r"\bdistribution\b",
        r"\bfrequency\b",
        r"\bproportion\b",
        r"\bcategory distribution\b",
        r"\bchurn breakdown\b"
    ],

    "get_eda_report": [
        r"\beda\b",
        r"\bexploratory data analysis\b",
        r"\bcomplete analysis\b",
        r"\bcomprehensive analysis\b",
        r"\bfull dataset analysis\b"
    ],

    "create_visualizations": [
        r"\bvisualization\b",
        r"\bvisualize\b",
        r"\bchart\b",
        r"\bplot\b",
        r"\bhistogram\b",
        r"\bheatmap\b",
        r"\bscatter plot\b",
        r"\bbar chart\b"
    ],

    "compare_groups": [
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bversus\b",
        r"\bgroup wise\b",
        r"\bgroup-wise\b"
    ],

    "detect_outliers": [
        r"\boutlier\b",
        r"\boutliers\b",
        r"\banomalies\b",
        r"\bunusual values\b",
        r"\bextreme values\b"
    ],

    "run_t_test": [
        r"\bt-test\b",
        r"\bwelch test\b",
        r"\bsignificant difference\b",
        r"\bstatistical difference\b",
        r"\btest difference in means\b"
    ],

    "run_chi_square_test": [
        r"\bchi-square\b",
        r"\bchi square\b",
        r"\bassociation between categorical\b",
        r"\bcategorical association\b"
    ],

    "get_correlation_analysis": [
        r"\bcorrelation\b",
        r"\bcorrelated\b",
        r"\bcorrelations\b",
        r"\brelationship between numerical\b",
        r"\bstrongest relationship\b"
    ],

    "get_analytical_insights": [
        r"\binsights\b",
        r"\bkey findings\b",
        r"\bbusiness takeaways\b",
        r"\bactionable insights\b",
        r"\bpatterns\b"
    ]
}


def recommend_tools(question):

    if not isinstance(question, str):
        raise TypeError("Question must be a string")

    question = question.lower().strip()

    if not question:
        raise ValueError("Question cannot be empty")

    recommended_tools = []

    for tool_name, patterns in TOOL_RULES.items():

        for pattern in patterns:

            if re.search(pattern, question):

                recommended_tools.append(tool_name)

                break

    return recommended_tools
