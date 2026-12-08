
import os
import io
import hmac
import re

from io import BytesIO
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from dotenv import load_dotenv

# PDF generation
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    PageBreak,
    Preformatted
)



# Load Streamlit Cloud secrets into environment
secret_names = [
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "AGENT_MEMORY_DB",
    "APP_ENV",
    "APP_PASSWORD"
]

for secret_name in secret_names:

    try:
        secret_value = st.secrets.get(secret_name)

    except Exception:
        secret_value = None

    if secret_value and not os.getenv(secret_name):

        os.environ[secret_name] = str(secret_value)



# Production access protection
app_environment = os.getenv(
    "APP_ENV",
    "development"
).lower()

if app_environment == "production":

    expected_password = os.getenv("APP_PASSWORD")

    if not expected_password:

        st.error(
            "Application access password is not configured."
        )

        st.stop()

    entered_password = st.text_input(
        "Enter application access password",
        type="password"
    )

    if not entered_password or not hmac.compare_digest(
        entered_password,
        expected_password
    ):

        st.warning(
            "Access restricted. Enter the correct password."
        )

        st.stop()


# Import agent modules only after secrets are loaded
from agent.brain import (
    DataAnalystAgent,
    generate_dataset_fingerprint
)

from agent.memory import ConversationMemory



# ====================================
# INITIAL CONFIGURATION
# ====================================

load_dotenv()

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide"
)


DB_PATH = os.getenv(
    "AGENT_MEMORY_DB",
    "storage/agent_memory.db"
)


# ====================================
# SESSION STATE INITIALIZATION
# ====================================

if "agent" not in st.session_state:
    st.session_state.agent = None

if "active_fingerprint" not in st.session_state:
    st.session_state.active_fingerprint = None

if "active_dataset_name" not in st.session_state:
    st.session_state.active_dataset_name = None


# ====================================
# DATASET LOADER
# ====================================

def load_uploaded_dataset(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    extension = Path(
        uploaded_file.name
    ).suffix.lower()

    file_buffer = io.BytesIO(file_bytes)

    if extension == ".csv":

        df = pd.read_csv(file_buffer)

    elif extension == ".xlsx":

        df = pd.read_excel(
            file_buffer,
            engine="openpyxl"
        )

    else:

        raise ValueError(
            "Only CSV and XLSX files are supported."
        )

    if df.empty:

        raise ValueError(
            "The uploaded dataset is empty."
        )

    if df.columns.duplicated().any():

        raise ValueError(
            "The dataset contains duplicate column names. "
            "Please correct them before uploading."
        )

    return df


# ====================================
# REPORT GENERATOR
# ====================================

def create_conversation_report(agent):

    history = agent.get_history()

    metadata = agent.dataset_metadata

    report = f"""
# AI Data Analyst Report

## Dataset Information

- Dataset: {metadata['dataset_name']}
- Rows: {metadata['rows']}
- Columns: {metadata['columns']}
- Session ID: {agent.session_id}

## Columns

{', '.join(metadata['column_names'])}

---

## Conversation and Analytical Findings

"""

    for message in history:

        role = message["role"].capitalize()

        content = message["content"]

        report += f"\n### {role}\n\n{content}\n\n"

    return report



def create_pdf_report(agent):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45,
        title="AI Data Analyst Report"
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="SmallCode",
            parent=styles["Code"],
            fontSize=8,
            leading=11
        )
    )

    story = []

    metadata = agent.dataset_metadata

    # --------------------------------
    # REPORT HEADER
    # --------------------------------

    story.append(
        Paragraph(
            "AI Data Analyst Report",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            f"<b>Dataset:</b> {escape(metadata['dataset_name'])}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Rows:</b> {metadata['rows']}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Columns:</b> {metadata['columns']}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Session:</b> {escape(agent.session_id)}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    # --------------------------------
    # CONVERSATION HISTORY
    # --------------------------------

    story.append(
        Paragraph(
            "Analytical Conversation",
            styles["Heading1"]
        )
    )

    history = agent.get_history()

    for message in history:

        role = message["role"].capitalize()

        story.append(
            Paragraph(
                role,
                styles["Heading3"]
            )
        )

        in_code_block = False

        for line in message["content"].splitlines():

            if line.strip().startswith("```"):

                in_code_block = not in_code_block
                continue

            if not line.strip():

                story.append(Spacer(1, 5))
                continue

            # Keep PDF text compatible with built-in fonts
            safe_line = escape(
                line.encode(
                    "cp1252",
                    errors="replace"
                ).decode("cp1252")
            )

            if in_code_block:

                story.append(
                    Preformatted(
                        safe_line,
                        styles["SmallCode"]
                    )
                )

            elif line.startswith("### "):

                story.append(
                    Paragraph(
                        safe_line[4:],
                        styles["Heading3"]
                    )
                )

            elif line.startswith("## "):

                story.append(
                    Paragraph(
                        safe_line[3:],
                        styles["Heading2"]
                    )
                )

            elif line.startswith("# "):

                story.append(
                    Paragraph(
                        safe_line[2:],
                        styles["Heading1"]
                    )
                )

            elif line.startswith("- "):

                story.append(
                    Paragraph(
                        f"- {safe_line[2:]}",
                        styles["BodyText"]
                    )
                )

            else:

                # Basic Markdown emphasis
                safe_line = re.sub(
                    r"\*\*(.*?)\*\*",
                    r"<b>\1</b>",
                    safe_line
                )

                story.append(
                    Paragraph(
                        safe_line,
                        styles["BodyText"]
                    )
                )

            story.append(Spacer(1, 4))

    # --------------------------------
    # INCLUDE GENERATED CHARTS
    # --------------------------------

    chart_files = sorted(
        agent.visualization_dir.glob("*.png")
    )

    if chart_files:

        story.append(PageBreak())

        story.append(
            Paragraph(
                "Generated Visualizations",
                styles["Heading1"]
            )
        )

        for chart_path in chart_files:

            story.append(
                Paragraph(
                    escape(chart_path.stem.replace("_", " ").title()),
                    styles["Heading2"]
                )
            )

            chart = Image(
                str(chart_path),
                width=6.2 * inch,
                height=3.6 * inch,
                kind="proportional"
            )

            story.append(chart)
            story.append(Spacer(1, 15))

    # --------------------------------
    # PAGE NUMBER
    # --------------------------------

    def add_page_number(canvas, doc):

        canvas.saveState()

        canvas.setFont("Helvetica", 8)

        canvas.drawRightString(
            A4[0] - 45,
            25,
            f"Page {doc.page}"
        )

        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number
    )

    return buffer.getvalue()


# ====================================
# APPLICATION HEADER
# ====================================

st.title("📊 AI Data Analyst")

st.caption(
    "Upload a dataset, ask analytical questions "
    "and discover meaningful business insights."
)


# ====================================
# SIDEBAR
# ====================================

with st.sidebar:

    st.header("Data Workspace")

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx"],
        max_upload_size=20,
        key="dataset_uploader"
    )

    st.divider()

    st.caption(
        "Supported formats: CSV and XLSX"
    )

    st.info(
        "Do not upload confidential or sensitive "
        "business data to this learning application. "
        "Selected analytical results are sent to Gemini."
    )


# ====================================
# LOAD DATASET
# ====================================

df = None

current_fingerprint = None

if uploaded_file is not None:

    try:

        df = load_uploaded_dataset(
            uploaded_file
        )

        current_fingerprint = (
            generate_dataset_fingerprint(df)
        )

    except Exception as error:

        st.error(
            f"Unable to load dataset: {error}"
        )

        st.stop()


# ====================================
# HANDLE DATASET CHANGES
# ====================================

active_agent = st.session_state.agent

if (
    active_agent is not None
    and current_fingerprint is not None
    and current_fingerprint
    != st.session_state.active_fingerprint
):

    # Close old agent when a different dataset is uploaded
    active_agent.close()

    st.session_state.agent = None

    st.session_state.active_fingerprint = None

    st.session_state.active_dataset_name = None


# ====================================
# DATASET OVERVIEW
# ====================================

if df is not None:

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Columns",
        len(df.columns)
    )

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    col4.metric(
        "Duplicate Rows",
        int(df.duplicated().sum())
    )


# ====================================
# CONVERSATION MANAGEMENT
# ====================================

if df is not None:

    memory_store = ConversationMemory(
        db_path=DB_PATH
    )

    all_sessions = memory_store.list_sessions(
        limit=100
    )

    # Only show sessions belonging to this dataset
    matching_sessions = [

        session for session in all_sessions

        if (
            session["dataset_fingerprint"]
            == current_fingerprint
        )

    ]

    session_map = {

        session["session_id"]: (
            f"{session['title']} | "
            f"{session['updated_at'][:16]}"
        )

        for session in matching_sessions

    }

    with st.sidebar:

        st.subheader("Conversation Management")

        session_options = [
            "New conversation"
        ]

        if matching_sessions:

            session_options.append(
                "Resume previous conversation"
            )

        session_mode = st.radio(
            "Choose session",
            session_options
        )

        selected_session_id = None

        if (
            session_mode
            == "Resume previous conversation"
        ):

            selected_session_id = st.selectbox(
                "Previous conversations",
                options=list(session_map.keys()),
                format_func=lambda session_id:
                    session_map[session_id]
            )

        start_button = st.button(
            "Start / Load Analysis",
            type="primary",
            width="stretch"
        )

        if start_button:

            try:

                existing_agent = st.session_state.agent

                if (
                    existing_agent is not None
                    and not existing_agent.closed
                ):

                    existing_agent.close()

                if session_mode == "New conversation":

                    agent = DataAnalystAgent(

                        df=df,

                        dataset_name=uploaded_file.name,

                        memory_db=DB_PATH

                    )

                else:

                    agent = DataAnalystAgent(

                        df=df,

                        dataset_name=uploaded_file.name,

                        session_id=selected_session_id,

                        memory_db=DB_PATH

                    )

                st.session_state.agent = agent

                st.session_state.active_fingerprint = (
                    current_fingerprint
                )

                st.session_state.active_dataset_name = (
                    uploaded_file.name
                )

                st.success(
                    "Data Analyst Agent initialized."
                )

            except Exception as error:

                st.error(
                    f"Unable to initialize agent: {error}"
                )


# ====================================
# ACTIVE AGENT
# ====================================

agent = st.session_state.agent


if agent is None:

    st.info(
        "Upload a CSV or XLSX dataset and select "
        "'Start / Load Analysis' in the sidebar."
    )

    if df is not None:

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(100),
            width="stretch"
        )

    st.stop()


# ====================================
# ACTIVE SESSION INFORMATION
# ====================================

with st.sidebar:

    st.divider()

    st.subheader("Active Session")

    st.caption(
        f"Dataset: {agent.dataset_name}"
    )

    st.code(
        agent.session_id,
        language=None
    )

    if st.button(
        "Reset Conversation",
        width="stretch"
    ):

        try:

            agent.reset_memory()

            st.rerun()

        except Exception as error:

            st.error(str(error))


    if st.button(
    "Delete Current Conversation",
    width="stretch"
    ):

        try:

            current_session = agent.session_id

            agent.close()

            memory_store.delete_session(
                current_session
            )

            st.session_state.agent = None

            st.session_state.active_fingerprint = None

            st.session_state.active_dataset_name = None

            st.rerun()

        except Exception as error:

            st.error(
                f"Unable to delete conversation: {error}"
            )



    if st.button(
        "Close Session",
        width="stretch"
    ):

        agent.close()

        st.session_state.agent = None

        st.session_state.active_fingerprint = None

        st.session_state.active_dataset_name = None

        st.rerun()


# ====================================
# APPLICATION TABS
# ====================================

chat_tab, data_tab, charts_tab, report_tab = st.tabs([

    "💬 AI Analyst",

    "📋 Dataset",

    "📈 Visualizations",

    "📄 Reports"

])


# ====================================
# TAB 1: CHAT INTERFACE
# ====================================

with chat_tab:

    st.subheader("Ask Your Data Analyst")

    # Display previous conversation
    history = agent.get_history()

    for message in history:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )


    # Chat input
    prompt = st.chat_input(
        "Ask a question about your dataset...",
        key="analyst_chat_input",
        submit_mode="disable"
    )


    if prompt:

        with st.chat_message("user"):

            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner(
                "Analysing your dataset..."
            ):

                try:

                    answer = agent.ask(prompt)

                    st.markdown(answer)

                except Exception as error:

                    st.error(
                        str(error)
                    )


# ====================================
# TAB 2: DATASET INFORMATION
# ====================================

with data_tab:

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(100),
        width="stretch"
    )

    st.subheader("Column Information")

    column_information = pd.DataFrame({

        "Column": df.columns,

        "Data Type": [
            str(dtype) for dtype in df.dtypes
        ],

        "Missing Values": [
            int(value)
            for value in df.isnull().sum()
        ],

        "Unique Values": [
            int(value)
            for value in df.nunique(dropna=True)
        ]

    })

    st.dataframe(
        column_information,
        width="stretch"
    )

    st.subheader("Descriptive Statistics")

    st.dataframe(
        df.describe(include="all").transpose(),
        width="stretch"
    )


# ====================================
# TAB 3: VISUALIZATIONS
# ====================================


with charts_tab:

    st.subheader("Generated Visualizations")

    chart_directory = agent.visualization_dir

    if chart_directory.exists():

        chart_files = sorted(
            chart_directory.glob("*.png")
        )

        if chart_files:

            chart_filter = st.selectbox(
                "Filter visualizations",
                [
                    "All",
                    "Histograms",
                    "Bar Charts",
                    "Correlation Heatmap"
                ]
            )

            suffix_map = {
                "Histograms": "_histogram.png",
                "Bar Charts": "_bar_chart.png",
                "Correlation Heatmap": "_heatmap.png"
            }

            if chart_filter == "All":

                selected_charts = chart_files

            else:

                suffix = suffix_map[chart_filter]

                selected_charts = [
                    chart
                    for chart in chart_files
                    if chart.name.endswith(suffix)
                ]

            if selected_charts:

                columns = st.columns(2)

                for index, chart_path in enumerate(
                    selected_charts
                ):

                    with columns[index % 2]:

                        chart_title = (
                            chart_path.stem
                            .replace("_", " ")
                            .title()
                        )

                        st.markdown(
                            f"**{chart_title}**"
                        )

                        st.image(
                            str(chart_path),
                            width="stretch"
                        )

                        with open(chart_path, "rb") as file:

                            st.download_button(
                                "Download chart",
                                data=file.read(),
                                file_name=chart_path.name,
                                mime="image/png",
                                key=f"download_{chart_path.name}"
                            )

            else:

                st.info(
                    "No charts available for this category."
                )

        else:

            st.info(
                "No visualizations generated yet. "
                "Ask the agent to create charts."
            )

    else:

        st.info(
            "Your visualization directory is empty."
        )



# ====================================
# TAB 4: REPORT DOWNLOAD
# ====================================


with report_tab:

    st.subheader("Download Analytical Reports")

    history = agent.get_history()

    if history:

        markdown_report = create_conversation_report(
            agent
        )

        pdf_report = create_pdf_report(
            agent
        )

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(

                label="Download Markdown",

                data=markdown_report,

                file_name="data_analyst_report.md",

                mime="text/markdown",

                width="stretch"

            )

        with col2:

            st.download_button(

                label="Download PDF",

                data=pdf_report,

                file_name="data_analyst_report.pdf",

                mime="application/pdf",

                width="stretch"

            )

        st.success(
            "Your analytical report is ready."
        )

    else:

        st.info(
            "Start an analytical conversation "
            "to generate your report."
        )
