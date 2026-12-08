
import json

from agent.execution_guard import ExecutionGuard
from agent.result_validator import validate_payload
from agent.tool_router import recommend_tools
from agent.tools import create_data_tools


def test_tool_registry(sample_df):

    tools = create_data_tools(sample_df)

    assert len(tools) == 11

    tool_map = {
        tool.__name__: tool
        for tool in tools
    }

    assert "get_eda_report" in tool_map

    result = json.loads(
        tool_map["get_numerical_summary"]("Age")
    )

    assert result["status"] == "success"

    assert "validation" in result


def test_invalid_result_detection():

    result = validate_payload(
        "get_correlation_analysis",
        {
            "correlation": 1.8
        }
    )

    assert result["status"] == "invalid"


def test_tool_router():

    result = recommend_tools(
        "Find unusual monthly charges"
    )

    assert "detect_outliers" in result


def test_execution_guard():

    guard = ExecutionGuard(
        max_calls_per_request=3,
        max_calls_per_tool=2
    )

    def sample_tool(column):
        return "executed"

    protected_tool = guard.protect(sample_tool)

    assert protected_tool("Age") == "executed"

    duplicate = json.loads(
        protected_tool("Age")
    )

    assert duplicate["status"] == "blocked"

    assert protected_tool("Salary") == "executed"

    per_tool_block = json.loads(
        protected_tool("Tenure")
    )

    assert per_tool_block["status"] == "blocked"
