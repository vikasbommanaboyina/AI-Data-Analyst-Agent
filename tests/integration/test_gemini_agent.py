
import os
import pytest

from dotenv import load_dotenv

from agent.brain import DataAnalystAgent


load_dotenv()


pytestmark = [
    pytest.mark.gemini,
    pytest.mark.skipif(
        os.getenv("RUN_GEMINI_TESTS") != "1"
        or not os.getenv("GEMINI_API_KEY"),
        reason="Gemini integration tests are disabled"
    )
]


def test_agent_function_calling(sample_df):

    agent = DataAnalystAgent(sample_df)

    try:

        answer = agent.ask(
            "Use get_dataset_overview to find "
            "the exact number of customer records."
        )

        assert answer

        usage = agent.execution_guard.get_usage()

        assert usage["total_calls"] >= 1

    finally:

        agent.close()
