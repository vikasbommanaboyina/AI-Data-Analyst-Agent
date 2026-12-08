"""Streamlit interface for the AI Data Analyst Agent."""

from __future__ import annotations

import hmac
import io
import os
import re
from html import escape
from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# PDF generation dependencies
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as ReportLabImage,
    PageBreak,
    Preformatted,
)


# ============================================================================
# APPLICATION CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent

# Load local development settings before importing the agent modules.
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Streamlit requires page configuration before other Streamlit UI commands.
st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide",
)


# ============================================================================
# LOAD STREAMLIT CLOUD SECRETS
# ============================================================================

SECRET_NAMES = (
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "AGENT_MEMORY_DB",
    "APP_ENV",
    "APP_PASSWORD",
)

for secret_name in SECRET_NAMES:
    try:
        secret_value = st.secrets.get(secret_name)
    except Exception:
        # No Streamlit secrets file is normal during local development.
        secret_value = None

    # Cloud secrets take precedence over local environment variables.
    if secret_value is not None and str(secret_value).strip():
        os.environ[secret_name] = str(secret_value).strip()


# ============================================================================
# OPTIONAL PASSWORD GATE FOR DEPLOYED APP
# ============================================================================

APP_ENV = os.getenv("APP_ENV", "development").strip().lower()

if APP_ENV == "production":
    expected_password = os.getenv("APP_PASSWORD", "").strip()

    if not expected_password:
        st.error("Application access password is not configured.")
        st.stop()

    entered_password = st.text_input(
        "Enter application access password",
        type="password",
        key="app_access_password",
    )

    if not entered_password or not hmac.compare_digest(
        entered_password,
        expected_password,
    ):
        st.warning("Access restricted. Enter the correct password.")
        st.stop()