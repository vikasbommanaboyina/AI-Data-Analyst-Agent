
# AI Data Analyst Agent

An AI-powered Data Analyst Agent built using Python, Google Gemini, Pandas and Streamlit.

The application allows users to upload datasets, ask questions in natural language, perform exploratory data analysis, generate visualizations and obtain data-driven business insights.

## Project Overview

The AI Data Analyst Agent combines a Large Language Model (LLM) with Python analytical tools.

Instead of relying on an LLM to perform calculations directly, the agent identifies suitable analytical functions, executes them through Python and uses their results to generate explanations.

## Key Features

- CSV and Excel dataset uploads.
- Automated dataset inspection.
- Missing-value and duplicate handling.
- Exploratory Data Analysis (EDA).
- Numerical and categorical analysis.
- Automated visualization generation.
- Group-wise statistical analysis.
- IQR-based outlier detection.
- Welch's independent samples t-test.
- Chi-square test of independence.
- Pearson and Spearman correlation analysis.
- Automated analytical insights.
- LLM-based Python function calling.
- Conversation memory using SQLite.
- Dataset-specific conversation sessions.
- PDF and Markdown report generation.

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| AI Model | Google Gemini |
| AI SDK | Google GenAI SDK |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Statistics | SciPy |
| Database | SQLite |
| User Interface | Streamlit |
| PDF Generation | ReportLab |
| Testing | Pytest |
| Version Control | Git and GitHub |

## Architecture

The application follows a modular architecture.

User
  |
  v
Streamlit Interface
  |
  v
Data Analyst Agent
  |
  +---- Gemini LLM
  |
  +---- Tool Router
  |
  +---- Execution Guard
  |
  +---- Result Validator
  |
  v
Python Analytical Tools
  |
  +---- Dataset Inspection
  |
  +---- Data Cleaning
  |
  +---- EDA
  |
  +---- Statistical Analysis
  |
  +---- Visualization
  |
  v
Analytical Results
  |
  v
Gemini Response
  |
  v
Streamlit Interface

SQLite maintains persistent conversation information.

## Project Structure

DataAnalystAgent/
|
+-- agent/
|   +-- brain.py
|   +-- tools.py
|   +-- memory.py
|   +-- tool_router.py
|   +-- tool_safety.py
|   +-- execution_guard.py
|   +-- result_validator.py
|
+-- analysis/
|   +-- data_loader.py
|   +-- data_inspector.py
|   +-- data_cleaner.py
|   +-- eda.py
|   +-- visualization.py
|   +-- advanced_analytics.py
|
+-- tests/
|   +-- unit/
|   +-- integration/
|   +-- conftest.py
|
+-- data/
+-- reports/
+-- storage/
+-- app.py
+-- requirements.txt
+-- requirements-dev.txt
+-- .env.example
+-- .gitignore
+-- pytest.ini
+-- README.md

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL

cd DataAnalystAgent
```

### 2. Create a virtual environment

```bash
python3 -m venv analyst_env
```

Activate it:

Mac/Linux:

```bash
source analyst_env/bin/activate
```

Windows:

```bash
analyst_env\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the environment template:

```bash
cp .env.example .env
```

Add your Gemini API key to `.env`.

GEMINI_API_KEY=your_api_key

GEMINI_MODEL=your_supported_gemini_model

AGENT_MEMORY_DB=storage/agent_memory.db

Never commit your actual API key.

### 5. Launch the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Analytical Tools

The agent currently has 11 analytical tools.

| Tool | Responsibility |
|---|---|
| get_dataset_overview | Dataset profiling |
| get_numerical_summary | Descriptive statistics |
| get_categorical_distribution | Category frequencies |
| get_eda_report | Complete EDA |
| create_visualizations | Automated charts |
| compare_groups | Group-wise analysis |
| detect_outliers | Outlier detection |
| run_t_test | Welch's t-test |
| run_chi_square_test | Categorical association |
| get_correlation_analysis | Feature correlation |
| get_analytical_insights | Automated observations |

## Memory Management

SQLite stores:

- Conversation sessions.
- User questions.
- Assistant responses.
- Gemini conversation history.
- Dataset metadata and fingerprints.

Each conversation is associated with its dataset fingerprint to prevent accidental restoration against a different dataset.

## Testing

Run local tests:

```bash
pytest -q
```

Run tests with coverage:

```bash
pytest --cov=analysis --cov=agent
```

Run Gemini integration tests:

```bash
RUN_GEMINI_TESTS=1 pytest -m gemini -v
```

Gemini integration tests require valid API credentials, network access and available model quota.

## Important Limitations

- Gemini API availability and usage limits affect live agent interactions.
- Analytical results depend on input data quality.
- Correlation does not establish causation.
- Statistical tests require appropriate assumptions and sample sizes.
- The SQLite database is local and is not encrypted.
- The application is a development prototype and requires additional security hardening before handling confidential datasets or public production traffic.

## Future Enhancements

- Advanced statistical analysis.
- Improved automated feature selection.
- Persistent analytical knowledge.
- Interactive dashboards.
- More comprehensive report exports.
- Authentication and user management.
- Cloud deployment.

## Project Status

Development prototype.

Full end-to-end verification, including Gemini tool calling, conversation restoration and application deployment, remains pending.

## Author

Add your name and GitHub profile here.
