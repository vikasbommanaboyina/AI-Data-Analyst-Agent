
import os
import json
import hashlib
import logging

import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError


from agent.tools import create_data_tools
from agent.memory import ConversationMemory
from agent.execution_guard import ExecutionGuard
from agent.tool_router import recommend_tools

import re
from io import BytesIO
from html import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    PageBreak,
    Preformatted
)


# ====================================
# INITIAL CONFIGURATION
# ====================================

load_dotenv()

logger = logging.getLogger(__name__)


# ====================================
# DATASET FINGERPRINT
# ====================================

def generate_dataset_fingerprint(df):

    """
    Generate a fingerprint using the dataset's
    schema, values and index.

    Used to ensure that a saved conversation
    belongs to the correct dataset.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a Pandas DataFrame")

    schema = {

        "shape": list(df.shape),

        "columns": [
            str(column) for column in df.columns
        ],

        "dtypes": [
            str(dtype) for dtype in df.dtypes
        ]

    }

    schema_bytes = json.dumps(
        schema,
        sort_keys=True,
        default=str
    ).encode("utf-8")

    try:

        data_hash = pd.util.hash_pandas_object(
            df,
            index=True
        ).values.tobytes()

    except TypeError:

        # Fallback for complex object columns
        data_hash = pd.util.hash_pandas_object(
            df.astype("string"),
            index=True
        ).values.tobytes()

    fingerprint = hashlib.sha256(
        schema_bytes + data_hash
    ).hexdigest()

    return fingerprint


# ====================================
# DATA ANALYST AGENT
# ====================================

class DataAnalystAgent:


    # ====================================
    # CONSTRUCTOR
    # ====================================

    def __init__(
        self,
        df,
        session_id=None,
        dataset_name="uploaded_dataset",
        memory_db=None
    ):

        # --------------------------------
        # 1. VALIDATE DATASET
        # --------------------------------

        if not isinstance(df, pd.DataFrame):

            raise TypeError(
                "Input must be a Pandas DataFrame"
            )

        if df.empty:

            raise ValueError(
                "Dataset cannot be empty"
            )

        # Maintain an independent dataset copy
        self.df = df.copy(deep=True)

        self.dataset_name = dataset_name

        self.closed = False


        # --------------------------------
        # 2. DATASET IDENTIFICATION
        # --------------------------------

        self.dataset_fingerprint = (
            generate_dataset_fingerprint(self.df)
        )

        self.dataset_metadata = {

            "dataset_name": dataset_name,

            "rows": int(len(self.df)),

            "columns": int(len(self.df.columns)),

            "column_names": [
                str(column)
                for column in self.df.columns
            ],

            "data_types": {
                str(column): str(dtype)
                for column, dtype in self.df.dtypes.items()
            },

            "fingerprint": self.dataset_fingerprint

        }


        # --------------------------------
        # 3. INITIALIZE PERSISTENT MEMORY
        # --------------------------------

        db_path = (

            memory_db

            or os.getenv(
                "AGENT_MEMORY_DB",
                "storage/agent_memory.db"
            )

        )

        self.memory_store = ConversationMemory(
            db_path=db_path
        )


        # --------------------------------
        # 4. CREATE OR RESUME SESSION
        # --------------------------------

        self.session_id = self.memory_store.open_session(

            dataset_name=dataset_name,

            dataset_fingerprint=self.dataset_fingerprint,

            dataset_metadata=self.dataset_metadata,

            session_id=session_id

        )


        self.visualization_dir = (
            Path("reports")
            / "visualizations"
            / self.session_id
        )

        self.visualization_dir.mkdir(
        parents=True,
        exist_ok=True
        )

        # --------------------------------
        # 5. RESTORE PREVIOUS CHAT HISTORY
        # --------------------------------

        saved_history = (
            self.memory_store.load_model_history(
                self.session_id
            )
        )

        restored_history = [

            types.Content.model_validate(item)

            for item in saved_history

        ]


        # --------------------------------
        # 6. LOAD API CONFIGURATION
        # --------------------------------

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:

            raise RuntimeError(
                "GEMINI_API_KEY is missing from .env"
            )

        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash"
        )


        # --------------------------------
        # 7. INITIALIZE GEMINI CLIENT
        # --------------------------------

        self.client = genai.Client(
            api_key=api_key
        )


        # --------------------------------
        # 8. INITIALIZE EXECUTION GUARD
        # --------------------------------

        self.execution_guard = ExecutionGuard(

            max_calls_per_request=8,

            max_calls_per_tool=3

        )


        # --------------------------------
        # 9. REGISTER ANALYTICAL TOOLS
        # --------------------------------

        self.tools = create_data_tools(
            self.df,
            execution_guard=self.execution_guard,
            output_dir=str(self.visualization_dir)
        )


        # --------------------------------
        # 10. DEFINE AGENT INSTRUCTIONS
        # --------------------------------

        self.system_instruction = """

        You are an experienced AI Data Analyst Agent.

        Your responsibility is to analyse datasets,
        identify patterns, perform statistical analysis
        and generate meaningful business insights.


        ====================================
        GENERAL RESPONSIBILITIES
        ====================================

        1. Understand the user's analytical question.

        2. Select appropriate Python analytical tools.

        3. Use actual tool results for dataset-specific facts.

        4. Never invent numerical findings.

        5. Explain findings in clear business language.

        6. Distinguish correlation from causation.

        7. Mention limitations when data is insufficient.

        8. Never claim an operation succeeded unless
           its corresponding tool confirms success.


        ====================================
        DATASET ANALYSIS
        ====================================

        Use get_dataset_overview to inspect dataset structure.

        Use get_numerical_summary for numerical statistics.

        Use get_categorical_distribution for category frequencies.

        Use get_eda_report for comprehensive exploratory
        data analysis.

        Use create_visualizations when charts are requested.


        ====================================
        ADVANCED ANALYTICS
        ====================================

        Use compare_groups for group-wise comparison.

        Use detect_outliers to identify potential outliers.

        Never remove outliers automatically.

        Use run_t_test to compare means between
        two independent groups.

        Use run_chi_square_test to investigate associations
        between categorical variables.

        Use get_correlation_analysis for numerical
        feature relationships.

        Use get_analytical_insights for automated
        analytical observations.


        ====================================
        STATISTICAL RULES
        ====================================

        1. Report p-values and significance levels.

        2. Do not interpret statistical significance
           as proof of causation.

        3. Mention small sample limitations.

        4. Respect expected-frequency warnings.

        5. Do not treat identifiers as meaningful
           numerical measurements.

        6. Exclude identifiers from correlation analysis
           when appropriate.

        7. Never claim that a correlation establishes
           a causal relationship.


        ====================================
        ANALYTICAL RESULT VALIDATION
        ====================================

        1. Inspect the validation metadata returned
           by analytical tools.

        2. If status is invalid, do not present the
           result as a reliable finding.

        3. If warnings exist, disclose relevant limitations.

        4. Verify statistical significance against
           the returned p-value and alpha.

        5. Do not claim validation proves an
           analytical conclusion is correct.


        ====================================
        TOOL ERROR HANDLING
        ====================================

        1. Check the status of every tool response.

        2. Treat blocked or failed tool calls as failures.

        3. Do not invent values when a tool fails.

        4. Explain errors clearly to the user.

        5. Do not repeatedly invoke an identical
           tool with identical invalid arguments.


        ====================================
        VISUALIZATION
        ====================================

        1. Use create_visualizations for chart generation.

        2. Report the actual file paths returned.

        3. Do not claim to have visually inspected
           an image when only its file path is available.


        ====================================
        CONVERSATION MEMORY
        ====================================

        1. Remember the conversation within this session.

        2. Understand follow-up questions.

        3. Do not ask the user to repeat previously
           supplied information.

        4. Do not assume a new dataset has the same
           columns as a previous dataset.

        5. Use the current dataset's available tools
           for dataset-specific calculations.


        ====================================
        ROUTING
        ====================================

        Tool recommendations are advisory.

        Evaluate the actual user objective.

        Select only necessary tools.

        You may ignore router recommendations
        or select additional tools when appropriate.


        ====================================
        EXECUTION SAFETY
        ====================================

        1. Use only registered analytical tools.

        2. Never execute arbitrary Python code.

        3. Never modify the original dataset unless
           explicitly permitted through an appropriate tool.

        4. Respect tool execution limits.


        ====================================
        RESPONSE STYLE
        ====================================

        Provide clear, structured responses.

        Explain important analytical findings.

        Include numerical evidence.

        Mention relevant limitations.

        Avoid unsupported recommendations.

        """

        
        # --------------------------------
        # 11. CONFIGURE GEMINI
        # --------------------------------

        self.config = types.GenerateContentConfig(

            system_instruction=self.system_instruction,

            tools=self.tools,

            temperature=0.2,

            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(

                    maximum_remote_calls=8

                )
            )

        )


        # --------------------------------
        # 12. START OR RESTORE CHAT
        # --------------------------------

        self.chat = self._create_chat(
            history=restored_history
        )


        print("\n[AGENT INITIALIZED]")

        print(f"Model: {self.model}")

        print(f"Dataset: {self.dataset_name}")

        print(f"Session ID: {self.session_id}")

        print(f"Available tools: {len(self.tools)}")

        print(
            "Previous messages restored:",
            len(
                self.memory_store.get_messages(
                    self.session_id
                )
            )
        )


    # ====================================
    # CREATE CHAT SESSION
    # ====================================

    def _create_chat(self, history=None):

        return self.client.chats.create(

            model=self.model,

            config=self.config,

            history=history or []

        )


    # ====================================
    # SERIALIZE GEMINI CHAT HISTORY
    # ====================================

    def _serialize_chat_history(self):

        history = self.chat.get_history(
            curated=True
        )

        serialized_history = [

            item.model_dump(

                mode="json",

                exclude_none=True

            )

            for item in history

        ]

        return serialized_history


    # ====================================
    # ASK THE DATA ANALYST AGENT
    # ====================================

    def ask(self, question: str):

        if self.closed:

            raise RuntimeError(
                "Agent has already been closed"
            )

        if not isinstance(question, str):

            raise TypeError(
                "Question must be a string"
            )

        if not question.strip():

            raise ValueError(
                "Question cannot be empty"
            )


        print("\n[AGENT RECEIVED QUESTION]")

        print(question)


        # --------------------------------
        # 1. RESET EXECUTION BUDGET
        # --------------------------------

        self.execution_guard.begin_request()

        print("\n[EXECUTION BUDGET RESET]")


        # --------------------------------
        # 2. TOOL ROUTER
        # --------------------------------

        suggestions = recommend_tools(
            question
        )

        print("\n[TOOL ROUTER SUGGESTIONS]")

        print(suggestions)


        # --------------------------------
        # 3. PREPARE ROUTED QUESTION
        # --------------------------------

        if suggestions:

            routed_question = f"""

            User question:

            {question}


            Suggested analytical tools:

            {suggestions}


            These suggestions are generated
            through keyword-based routing.

            Evaluate the actual user objective.

            Select only the appropriate tools.

            You may select additional tools
            when necessary.

            """

        else:

            routed_question = question


        # --------------------------------
        # 4. SEND REQUEST TO GEMINI
        # --------------------------------

        try:

            response = self.chat.send_message(
                routed_question
            )


            # --------------------------------
            # 5. EXTRACT FINAL RESPONSE
            # --------------------------------

            answer = (
                response.text
                or "No text response received."
            )


            # --------------------------------
            # 6. SAVE COMPLETE MODEL HISTORY
            # --------------------------------

            model_history = (
                self._serialize_chat_history()
            )


            # --------------------------------
            # 7. SAVE CONVERSATION TO SQLITE
            # --------------------------------

            try:

                self.memory_store.save_turn(

                    session_id=self.session_id,

                    user_message=question,

                    assistant_message=answer,

                    model_history=model_history

                )

                print("\n[MEMORY SAVED]")

            except Exception:

                logger.exception(
                    "Unable to save conversation to SQLite."
                )

                print(
                    "\n[MEMORY SAVE WARNING]"
                )


            # --------------------------------
            # 8. DISPLAY EXECUTION SUMMARY
            # --------------------------------

            print("\n[EXECUTION SUMMARY]")

            print(
                self.execution_guard.get_usage()
            )


            return answer


        # --------------------------------
        # 9. GEMINI API ERROR HANDLING
        # --------------------------------

        except APIError as error:

            print("\n[GEMINI API ERROR]")

            if error.code == 503:

                raise RuntimeError(
                    "Gemini is temporarily unavailable. "
                    "Please retry when the service recovers."
                ) from error

            elif error.code == 429:

                raise RuntimeError(
                    "Gemini API rate limit or quota reached. "
                    "Check API usage and limits."
                ) from error

            elif error.code in (401, 403):

                raise RuntimeError(
                    "Gemini API authentication or permission "
                    "failure. Check your API key and access."
                ) from error

            else:

                raise RuntimeError(
                    f"Gemini API request failed: {error}"
                ) from error

        finally:

            print("\n[REQUEST FINISHED]")


    # ====================================
    # GET CONVERSATION HISTORY
    # ====================================

    def get_history(self):

        if self.closed:

            raise RuntimeError(
                "Agent has already been closed"
            )

        return self.memory_store.get_messages(
            self.session_id
        )


    # ====================================
    # GET CURRENT GEMINI MODEL HISTORY
    # ====================================

    def get_model_history(self):

        if self.closed:

            raise RuntimeError(
                "Agent has already been closed"
            )

        return self.chat.get_history(
            curated=True
        )


    # ====================================
    # LIST SAVED CONVERSATIONS
    # ====================================

    def list_sessions(self, limit=20):

        if self.closed:

            raise RuntimeError(
                "Agent has already been closed"
            )

        return self.memory_store.list_sessions(
            limit=limit
        )


    # ====================================
    # RESET CONVERSATION MEMORY
    # ====================================

    def reset_memory(self):

        if self.closed:

            raise RuntimeError(
                "Agent has already been closed"
            )

        # Clear persistent conversation history
        self.memory_store.clear_history(
            self.session_id
        )

        # Create a fresh Gemini chat
        self.chat = self._create_chat(
            history=[]
        )

        print("\n[MEMORY RESET]")

        print(
            "A new conversation has started."
        )


    # ====================================
    # CLOSE AGENT
    # ====================================

    def close(self):

        if not self.closed:

            self.client.close()

            self.closed = True

            print("\n[AGENT CLOSED]")
