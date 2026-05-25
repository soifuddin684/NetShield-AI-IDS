import textwrap

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_option_menu import option_menu


# --------------------------------------------------
# Load saved machine learning files
# --------------------------------------------------
model = joblib.load("models/best_model.pkl")
feature_names = joblib.load("models/feature_names.pkl")
scaler = joblib.load("models/scaler.pkl")
model_results = joblib.load("models/model_results.pkl")
best_model_name = joblib.load("models/best_model_name.pkl")


# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="NetShield AI",
    page_icon="🛡️",
    layout="wide"
)


# --------------------------------------------------
# CSS Design
# --------------------------------------------------
st.markdown(
    textwrap.dedent(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

        * {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(37, 99, 235, 0.13), transparent 28%),
                radial-gradient(circle at top right, rgba(16, 185, 129, 0.08), transparent 26%),
                linear-gradient(135deg, #05070d 0%, #0b1020 50%, #05070d 100%);
            color: #e5e7eb;
        }

        header, footer, #MainMenu {
            visibility: hidden;
        }

        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        [data-testid="stSidebar"] {
            display: none !important;
        }

        .block-container {
            padding-top: 1.2rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            padding-bottom: 3rem;
            max-width: 1320px !important;
            margin-left: auto !important;
            margin-right: auto !important;
}

        .hero {
            background:
                linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(17, 24, 39, 0.82)),
                radial-gradient(circle at top right, rgba(37, 99, 235, 0.28), transparent 38%),
                radial-gradient(circle at bottom left, rgba(16, 185, 129, 0.13), transparent 34%);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 30px;
            padding: 24px 34px;
            margin-bottom: 14px;
            box-shadow: 0 28px 80px rgba(0, 0, 0, 0.38);
            transition: all 0.28s ease-in-out;
        }

        .hero:hover {
            transform: translateY(-2px);
            border-color: rgba(96, 165, 250, 0.28);
            box-shadow: 0 34px 90px rgba(0, 0, 0, 0.45);
        }

        .hero-kicker {
            color: #60a5fa;
            font-size: 12px;
            font-weight: 900;
            letter-spacing: 2.4px;
            text-transform: uppercase;
            margin-bottom: 10px;
        }

        .hero-title {
            color: #f8fafc;
            font-size: 42px;
            font-weight: 900;
            letter-spacing: -1.7px;
            line-height: 1.05;
            margin-bottom: 12px;
        }

        .hero-subtitle {
            color: #a7b4c8;
            font-size: 14px;
            line-height: 1.55;
            max-width: 950px;
        }

        .top-navbar {
            background: rgba(8, 11, 18, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.13);
            border-radius: 22px;
            padding: 10px 14px;
            margin-bottom: 18px;
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
            backdrop-filter: blur(18px);
            transition: all 0.28s ease-in-out;
        }

        .top-navbar:hover {
            border-color: rgba(96, 165, 250, 0.26);
            box-shadow: 0 22px 58px rgba(0, 0, 0, 0.35);
        }

        .left-panel {
            background:
                linear-gradient(145deg, rgba(15, 23, 42, 0.94), rgba(8, 11, 18, 0.96));
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 28px;
            padding: 24px;
            box-shadow: 0 24px 65px rgba(0, 0, 0, 0.36);
            transition: all 0.28s ease-in-out;
            min-height: 690px;
        }

        .left-panel:hover {
            transform: translateY(-2px);
            border-color: rgba(96, 165, 250, 0.30);
            box-shadow: 0 30px 75px rgba(0, 0, 0, 0.46);
        }

        .brand-row {
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 18px;
        }

        .brand-logo {
            width: 56px;
            height: 56px;
            border-radius: 18px;
            background: linear-gradient(135deg, #1d4ed8, #2563eb);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #ffffff;
            font-size: 27px;
            font-weight: 900;
            box-shadow: 0 16px 38px rgba(37, 99, 235, 0.34);
        }

        .brand-title {
            color: #f8fafc;
            font-size: 23px;
            font-weight: 900;
            letter-spacing: -0.7px;
            line-height: 1.1;
        }

        .brand-subtitle {
            color: #8b9bb4;
            font-size: 12px;
            font-weight: 700;
            margin-top: 5px;
        }

        .panel-description {
            color: #9caec6;
            font-size: 13px;
            line-height: 1.65;
            margin-bottom: 18px;
        }

        .system-status {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.30);
            color: #a7f3d0;
            border-radius: 999px;
            padding: 10px 12px;
            font-size: 12px;
            font-weight: 900;
            margin-bottom: 22px;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            background: #10b981;
            border-radius: 50%;
            box-shadow: 0 0 12px rgba(16, 185, 129, 0.9);
        }

        .info-card {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 22px;
            padding: 16px;
            margin-top: 16px;
            transition: all 0.28s ease-in-out;
        }

        .info-card:hover {
            border-color: rgba(96, 165, 250, 0.26);
            background: rgba(15, 23, 42, 0.88);
        }

        .info-row {
            padding: 12px 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
        }

        .info-row:last-child {
            border-bottom: none;
        }

        .info-label {
            color: #64748b;
            font-size: 11px;
            font-weight: 900;
            text-transform: uppercase;
            letter-spacing: 1.4px;
            margin-bottom: 5px;
        }

        .info-value {
            color: #e5e7eb;
            font-size: 14px;
            font-weight: 800;
        }

        .panel-footer {
            color: #64748b;
            font-size: 12px;
            line-height: 1.6;
            text-align: center;
            padding-top: 22px;
        }

        .page-title {
            color: #f8fafc;
            font-size: 28px;
            font-weight: 900;
            letter-spacing: -0.5px;
            margin-top: 4px;
            margin-bottom: 6px;
        }

        .page-subtitle {
            color: #8b9bb4;
            font-size: 14px;
            margin-bottom: 22px;
        }

        .premium-card {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 24px;
            padding: 24px;
            box-shadow: 0 20px 55px rgba(0, 0, 0, 0.28);
            backdrop-filter: blur(16px);
            transition: all 0.28s ease-in-out;
        }

        .premium-card:hover {
            transform: translateY(-4px);
            border-color: rgba(96, 165, 250, 0.26);
            background: rgba(15, 23, 42, 0.92);
            box-shadow: 0 28px 70px rgba(0, 0, 0, 0.40);
        }

        .card-label {
            color: #7dd3fc;
            font-size: 12px;
            font-weight: 900;
            letter-spacing: 1.4px;
            text-transform: uppercase;
            margin-bottom: 8px;
        }

        .card-heading {
            color: #f8fafc;
            font-size: 21px;
            font-weight: 900;
            margin-bottom: 10px;
        }

        .card-text {
            color: #9caec6;
            font-size: 14px;
            line-height: 1.75;
        }

        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.80);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 22px;
            padding: 20px;
            box-shadow: 0 18px 48px rgba(0, 0, 0, 0.25);
            transition: all 0.28s ease-in-out;
        }

        div[data-testid="stMetric"]:hover {
            transform: translateY(-4px);
            border-color: rgba(96, 165, 250, 0.28);
            background: rgba(15, 23, 42, 0.94);
            box-shadow: 0 28px 70px rgba(0, 0, 0, 0.38);
        }

        div[data-testid="stMetricLabel"] {
            color: #8b9bb4;
            font-weight: 800;
        }

        div[data-testid="stMetricValue"] {
            color: #f8fafc;
            font-weight: 900;
        }

        .status-normal {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(15, 23, 42, 0.94));
            border: 1px solid rgba(16, 185, 129, 0.45);
            border-radius: 24px;
            padding: 26px;
            color: #d1fae5;
            font-size: 25px;
            font-weight: 900;
            text-align: center;
            margin-top: 22px;
            box-shadow: 0 22px 55px rgba(16, 185, 129, 0.10);
        }

        .status-attack {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.18), rgba(15, 23, 42, 0.94));
            border: 1px solid rgba(239, 68, 68, 0.45);
            border-radius: 24px;
            padding: 26px;
            color: #fee2e2;
            font-size: 25px;
            font-weight: 900;
            text-align: center;
            margin-top: 22px;
            box-shadow: 0 22px 55px rgba(239, 68, 68, 0.10);
        }

        .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #1d4ed8, #2563eb);
            color: #ffffff;
            border: 1px solid rgba(96, 165, 250, 0.28);
            border-radius: 16px;
            padding: 14px 22px;
            font-weight: 900;
            box-shadow: 0 16px 38px rgba(37, 99, 235, 0.20);
            transition: all 0.28s ease-in-out;
        }

        .stButton > button:hover {
            transform: translateY(-2px);
            background: linear-gradient(135deg, #1e40af, #1d4ed8);
            color: #ffffff;
            box-shadow: 0 20px 48px rgba(37, 99, 235, 0.32);
        }

        .stDownloadButton > button {
            width: 100%;
            background: rgba(15, 23, 42, 0.72);
            color: #93c5fd;
            border: 1px solid rgba(96, 165, 250, 0.38);
            border-radius: 16px;
            padding: 14px 22px;
            font-weight: 900;
        }

        [data-testid="stDataFrame"] {
            border-radius: 20px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.12);
        }

        .stFileUploader {
            background: rgba(15, 23, 42, 0.55);
            border-radius: 20px;
            padding: 12px;
            border: 1px dashed rgba(148, 163, 184, 0.22);
        }

        h1, h2, h3 {
            color: #f8fafc;
            font-weight: 900;
        }

        p, li {
            color: #cbd5e1;
        }

    /* ---------------- Responsive Design ---------------- */

/* Make top navbar wrap instead of overflowing */
.top-navbar {
    overflow-x: auto;
}

.top-navbar ul {
    flex-wrap: wrap !important;
}

/* Better scroll behavior */
.top-navbar::-webkit-scrollbar {
    height: 4px;
}

.top-navbar::-webkit-scrollbar-thumb {
    background: rgba(96, 165, 250, 0.45);
    border-radius: 999px;
}

/* Tablet screens */
@media screen and (max-width: 1100px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    .hero {
        padding: 28px 28px;
    }

    .hero-title {
        font-size: 40px;
    }

    .hero-subtitle {
        font-size: 15px;
    }

    .left-panel {
        min-height: auto;
        margin-bottom: 20px;
    }

    .premium-card {
        margin-bottom: 16px;
    }
}

/* Force custom sidebar + content to stack on smaller screens */
@media screen and (max-width: 900px) {
    div[data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
    }

    div[data-testid="column"] {
        width: 100% !important;
        flex: 1 1 100% !important;
    }

    .left-panel {
        width: 100%;
        min-height: auto;
    }

    .brand-row {
        align-items: center;
    }

    .top-navbar {
        padding: 8px;
        border-radius: 18px;
    }

    .hero {
        border-radius: 24px;
    }
}

/* Mobile screens */
@media screen and (max-width: 600px) {
    .block-container {
        padding-top: 0.7rem !important;
        padding-left: 0.7rem !important;
        padding-right: 0.7rem !important;
    }

    .hero {
        padding: 24px 20px;
        border-radius: 22px;
        margin-bottom: 12px;
    }

    .hero-kicker {
        font-size: 10px;
        letter-spacing: 1.6px;
    }

    .hero-title {
        font-size: 32px;
        letter-spacing: -1px;
    }

    .hero-subtitle {
        font-size: 13px;
        line-height: 1.6;
    }

    .top-navbar {
        margin-bottom: 16px;
    }

    .left-panel {
        padding: 18px;
        border-radius: 22px;
    }

    .brand-logo {
        width: 46px;
        height: 46px;
        font-size: 22px;
        border-radius: 15px;
    }

    .brand-title {
        font-size: 20px;
    }

    .brand-subtitle {
        font-size: 11px;
    }

    .panel-description {
        font-size: 12px;
    }

    .page-title {
        font-size: 24px;
    }

    .page-subtitle {
        font-size: 13px;
    }

    .premium-card {
        padding: 18px;
        border-radius: 20px;
    }

    .card-heading {
        font-size: 18px;
    }

    .card-text {
        font-size: 13px;
    }

    div[data-testid="stMetric"] {
        padding: 16px;
        border-radius: 18px;
    }

    .status-normal,
    .status-attack {
        font-size: 19px;
        padding: 20px;
        border-radius: 20px;
    }
}

/* Very small phones */
@media screen and (max-width: 420px) {
    .hero-title {
        font-size: 28px;
    }

    .hero-subtitle {
        font-size: 12px;
    }

    .brand-row {
        gap: 10px;
    }

    .top-navbar {
        overflow-x: scroll;
    }

    .page-title {
        font-size: 22px;
    }
}

.hero,
.top-navbar {
    max-width: 100%;
    margin-left: auto;
    margin-right: auto;
}

/* Fully responsive system panel */
.system-panel {
    background:
        linear-gradient(145deg, rgba(15, 23, 42, 0.92), rgba(8, 11, 18, 0.96));
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 26px;
    padding: 18px;
    margin-bottom: 18px;
    box-shadow: 0 24px 65px rgba(0, 0, 0, 0.34);
    display: grid;
    grid-template-columns: 260px 1fr;
    gap: 22px;
    align-items: center;
}

.system-panel:hover {
    border-color: rgba(96, 165, 250, 0.28);
    box-shadow: 0 30px 75px rgba(0, 0, 0, 0.42);
}

.system-brand {
    display: flex;
    align-items: center;
    gap: 14px;
}

.system-info-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
}

.system-info-box {
    background: rgba(15, 23, 42, 0.70);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 18px;
    padding: 15px 16px;
}

.system-info-box span {
    display: block;
    color: #64748b;
    font-size: 11px;
    font-weight: 900;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 6px;
}

.system-info-box b {
    color: #e5e7eb;
    font-size: 14px;
    font-weight: 900;
}

/* Responsive fixes */
@media screen and (max-width: 1100px) {
    .system-panel {
        grid-template-columns: 1fr;
    }

    .system-info-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}

@media screen and (max-width: 650px) {
    .block-container {
        padding-left: 0.8rem !important;
        padding-right: 0.8rem !important;
    }

    .hero {
        padding: 24px 20px;
    }

    .hero-title {
        font-size: 32px;
    }

    .hero-subtitle {
        font-size: 13px;
    }

    .top-navbar {
        overflow-x: auto;
        padding: 8px;
    }

    .system-info-grid {
        grid-template-columns: 1fr;
    }

    .system-panel {
        padding: 18px;
        border-radius: 22px;
    }

    .brand-logo {
        width: 46px;
        height: 46px;
        font-size: 22px;
    }

    .brand-title {
        font-size: 20px;
    }
}

        </style>
        """
    ),
    unsafe_allow_html=True
)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def prepare_single_input(input_data):
    data = pd.DataFrame([input_data])
    data = pd.get_dummies(data)

    for column in feature_names:
        if column not in data.columns:
            data[column] = 0

    data = data[feature_names]
    data_scaled = scaler.transform(data)

    return data_scaled


def predict_single_record(input_data):
    prepared_data = prepare_single_input(input_data)
    prediction = model.predict(prepared_data)

    if prediction[0] == 0:
        return "Normal Traffic"

    return "Malicious Traffic"


def prepare_uploaded_data(uploaded_data):
    data = uploaded_data.copy()

    removable_columns = ["attack", "level", "target", "Prediction"]

    for column in removable_columns:
        if column in data.columns:
            data = data.drop(column, axis=1)

    data = pd.get_dummies(data)

    for column in feature_names:
        if column not in data.columns:
            data[column] = 0

    data = data[feature_names]
    data_scaled = scaler.transform(data)

    return data_scaled


def show_accuracy_chart():
    model_names = []
    accuracy_scores = []
    f1_scores = []

    for model_name, result in model_results.items():
        model_names.append(model_name)
        accuracy_scores.append(round(result["accuracy"] * 100, 2))
        f1_scores.append(round(result["f1_score"] * 100, 2))

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=model_names,
            y=accuracy_scores,
            name="Accuracy",
            marker=dict(color="#2563eb", line=dict(color="#60a5fa", width=1.2)),
            hovertemplate="<b>%{x}</b><br>Accuracy: %{y}%<extra></extra>"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=model_names,
            y=f1_scores,
            name="F1 Score",
            mode="lines+markers",
            line=dict(color="#10b981", width=3),
            marker=dict(size=9),
            hovertemplate="<b>%{x}</b><br>F1 Score: %{y}%<extra></extra>"
        )
    )

    fig.update_layout(
        title=dict(text="Model Performance Overview", font=dict(size=20, color="#f8fafc"), x=0.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(color="#cbd5e1"),
        xaxis=dict(title="Machine Learning Models", gridcolor="rgba(148,163,184,0.10)"),
        yaxis=dict(title="Score (%)", range=[0, 100], gridcolor="rgba(148,163,184,0.12)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=35, r=30, t=70, b=40),
        height=420
    )

    st.plotly_chart(fig, use_container_width=True)


def show_radar_chart():
    fig = go.Figure()

    for model_name, result in model_results.items():
        values = [
            round(result["accuracy"] * 100, 2),
            round(result["precision"] * 100, 2),
            round(result["recall"] * 100, 2),
            round(result["f1_score"] * 100, 2)
        ]

        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=["Accuracy", "Precision", "Recall", "F1 Score"],
                fill="toself",
                name=model_name
            )
        )

    fig.update_layout(
        title=dict(text="Multi-Metric Model Comparison", font=dict(size=20, color="#f8fafc")),
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(
            bgcolor="rgba(15,23,42,0.55)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.14)"),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.14)")
        ),
        font=dict(color="#cbd5e1"),
        height=430,
        margin=dict(l=30, r=30, t=70, b=30)
    )

    st.plotly_chart(fig, use_container_width=True)


def show_confusion_matrix():
    matrix = model_results[best_model_name]["confusion_matrix"]

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Predicted Normal", "Predicted Attack"],
            y=["Actual Normal", "Actual Attack"],
            colorscale=[[0, "#0f172a"], [0.5, "#1d4ed8"], [1, "#10b981"]],
            text=matrix,
            texttemplate="%{text}",
            textfont=dict(size=18, color="#ffffff"),
            hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>"
        )
    )

    fig.update_layout(
        title=dict(text="Best Model Confusion Matrix", font=dict(size=20, color="#f8fafc")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(color="#cbd5e1"),
        height=430,
        margin=dict(l=30, r=30, t=70, b=40)
    )

    st.plotly_chart(fig, use_container_width=True)


def build_result_table():
    rows = []

    for model_name, result in model_results.items():
        rows.append(
            {
                "Model": model_name,
                "Accuracy (%)": round(result["accuracy"] * 100, 2),
                "Precision (%)": round(result["precision"] * 100, 2),
                "Recall (%)": round(result["recall"] * 100, 2),
                "F1 Score (%)": round(result["f1_score"] * 100, 2)
            }
        )

    return pd.DataFrame(rows)


# --------------------------------------------------
# Hero section
# --------------------------------------------------
st.markdown(
    textwrap.dedent(
        """
        <div class="hero">
            <div class="hero-kicker">Enterprise Security Analytics Platform</div>
            <div class="hero-title">NetShield AI</div>
            <div class="hero-subtitle">
                A premium machine learning based intrusion detection platform for network traffic classification,
                model intelligence, batch analysis, and defensive cybersecurity reporting.
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True
)


# --------------------------------------------------
# Top navigation
# --------------------------------------------------

selected_page = option_menu(
    menu_title=None,
    options=[
        "Dashboard",
        "Traffic Analysis",
        "Batch Detection",
        "Model Evaluation",
        "Documentation"
    ],
    icons=[
        "grid",
        "shield-check",
        "cloud-upload",
        "cpu",
        "journal-text"
    ],
    default_index=0,
    orientation="horizontal",
    styles={
        "container": {
            "padding": "0!important",
            "background-color": "transparent",
        },
        "icon": {
            "color": "#60a5fa",
            "font-size": "16px",
        },
        "nav-link": {
            "font-size": "14px",
            "font-weight": "800",
            "text-align": "center",
            "margin": "0px 4px",
            "color": "#8b9bb4",
            "border-radius": "15px",
            "padding": "12px 18px",
            "--hover-color": "rgba(37, 99, 235, 0.20)",
        },
        "nav-link-selected": {
            "background": "linear-gradient(135deg, #1d4ed8, #2563eb)",
            "color": "#ffffff",
            "border": "1px solid rgba(96, 165, 250, 0.28)",
            "box-shadow": "0 14px 34px rgba(37, 99, 235, 0.22)",
        },
    }
)


# --------------------------------------------------
# Main layout: custom left panel + content
# --------------------------------------------------

st.markdown("</div>", unsafe_allow_html=True)
system_panel_html = (
    f'<div class="system-panel">'
    f'<div class="system-brand">'
    f'<div class="brand-logo">N</div>'
    f'<div>'
    f'<div class="brand-title">NetShield AI</div>'
    f'<div class="brand-subtitle">Intrusion Detection System</div>'
    f'</div>'
    f'</div>'
    f'<div class="system-info-grid">'
    f'<div class="system-info-box"><span>Active Model</span><b>{best_model_name}</b></div>'
    f'<div class="system-info-box"><span>Dataset</span><b>NSL-KDD</b></div>'
    f'<div class="system-info-box"><span>Detection Mode</span><b>Binary Classification</b></div>'
    f'<div class="system-info-box"><span>Status</span><b>System Online</b></div>'
    f'</div>'
    f'</div>'
)

st.markdown(system_panel_html, unsafe_allow_html=True)

    # --------------------------------------------------
    # Dashboard page
    # --------------------------------------------------
if selected_page == "Dashboard":
        st.markdown('<div class="page-title">Executive Dashboard</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">High-level overview of IDS performance, model status, and system capability.</div>',
            unsafe_allow_html=True
        )

        best_accuracy = model_results[best_model_name]["accuracy"] * 100
        best_precision = model_results[best_model_name]["precision"] * 100
        best_f1 = model_results[best_model_name]["f1_score"] * 100

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Selected Model", best_model_name)
        col2.metric("Accuracy", str(round(best_accuracy, 2)) + "%")
        col3.metric("Precision", str(round(best_precision, 2)) + "%")
        col4.metric("F1 Score", str(round(best_f1, 2)) + "%")

        card_left, card_right = st.columns([1.35, 1])

        with card_left:
            st.markdown(
                textwrap.dedent(
                    """
                    <div class="premium-card">
                        <div class="card-label">System Overview</div>
                        <div class="card-heading">Network Threat Classification Engine</div>
                        <div class="card-text">
                            NetShield AI uses supervised machine learning to classify network traffic as normal or malicious.
                            The platform includes preprocessing, feature encoding, StandardScaler-based scaling, multi-model
                            training, best-model selection, single record analysis, batch traffic analysis, and report export.
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True
            )

        with card_right:
            st.markdown(
                textwrap.dedent(
                    f"""
                    <div class="premium-card">
                        <div class="card-label">Active Detection Status</div>
                        <div class="card-heading">Operational</div>
                        <div class="card-text">
                            Active model: <b>{best_model_name}</b><br>
                            Dataset: <b>NSL-KDD</b><br>
                            Output classes: <b>Normal / Malicious</b><br>
                            Interface: <b>Streamlit Web Dashboard</b>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True
            )

        st.markdown("### Performance Visualization")
        show_accuracy_chart()

    # --------------------------------------------------
    # Traffic analysis page
    # --------------------------------------------------
if selected_page == "Traffic Analysis":
        st.markdown('<div class="page-title">Single Traffic Analysis</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Enter network traffic feature values and classify the record using the trained best model.</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            duration = st.number_input("Duration", min_value=0, value=0)
            protocol_type = st.selectbox("Protocol Type", ["tcp", "udp", "icmp"])
            service = st.selectbox("Service", ["http", "private", "domain_u", "smtp", "ftp_data", "eco_i"])
            flag = st.selectbox("Connection Flag", ["SF", "S0", "REJ", "RSTR", "RSTO"])
            src_bytes = st.number_input("Source Bytes", min_value=0, value=181)
            dst_bytes = st.number_input("Destination Bytes", min_value=0, value=5450)

        with col2:
            land = st.number_input("Land", min_value=0, max_value=1, value=0)
            wrong_fragment = st.number_input("Wrong Fragment", min_value=0, value=0)
            urgent = st.number_input("Urgent", min_value=0, value=0)
            hot = st.number_input("Hot Indicators", min_value=0, value=0)
            num_failed_logins = st.number_input("Failed Login Attempts", min_value=0, value=0)
            logged_in = st.number_input("Login Status", min_value=0, max_value=1, value=1)

        with col3:
            count = st.number_input("Connection Count", min_value=0, value=8)
            srv_count = st.number_input("Service Count", min_value=0, value=8)
            same_srv_rate = st.number_input("Same Service Rate", min_value=0.0, value=1.0)
            diff_srv_rate = st.number_input("Different Service Rate", min_value=0.0, value=0.0)
            dst_host_count = st.number_input("Destination Host Count", min_value=0, value=9)
            dst_host_srv_count = st.number_input("Destination Host Service Count", min_value=0, value=9)

        input_data = {
            "duration": duration,
            "protocol_type": protocol_type,
            "service": service,
            "flag": flag,
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "land": land,
            "wrong_fragment": wrong_fragment,
            "urgent": urgent,
            "hot": hot,
            "num_failed_logins": num_failed_logins,
            "logged_in": logged_in,
            "num_compromised": 0,
            "root_shell": 0,
            "su_attempted": 0,
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "num_access_files": 0,
            "num_outbound_cmds": 0,
            "is_host_login": 0,
            "is_guest_login": 0,
            "count": count,
            "srv_count": srv_count,
            "serror_rate": 0.0,
            "srv_serror_rate": 0.0,
            "rerror_rate": 0.0,
            "srv_rerror_rate": 0.0,
            "same_srv_rate": same_srv_rate,
            "diff_srv_rate": diff_srv_rate,
            "srv_diff_host_rate": 0.0,
            "dst_host_count": dst_host_count,
            "dst_host_srv_count": dst_host_srv_count,
            "dst_host_same_srv_rate": 1.0,
            "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.11,
            "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0,
            "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0,
            "dst_host_srv_rerror_rate": 0.0
        }

        if st.button("Run Threat Analysis"):
            result = predict_single_record(input_data)

            if result == "Normal Traffic":
                st.markdown('<div class="status-normal">NORMAL TRAFFIC DETECTED</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-attack">MALICIOUS TRAFFIC DETECTED</div>', unsafe_allow_html=True)

    # --------------------------------------------------
    # Batch detection page
    # --------------------------------------------------
if selected_page == "Batch Detection":
        st.markdown('<div class="page-title">Batch Traffic Detection</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Upload a CSV file and classify multiple network traffic records in one run.</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader("Upload network traffic CSV", type=["csv"])

        if uploaded_file is not None:
            uploaded_data = pd.read_csv(uploaded_file)

            st.markdown("### Uploaded Data Preview")
            st.dataframe(uploaded_data.head(), use_container_width=True)

            if st.button("Analyze Uploaded Traffic"):
                prepared_data = prepare_uploaded_data(uploaded_data)
                predictions = model.predict(prepared_data)

                labels = []

                for prediction in predictions:
                    if prediction == 0:
                        labels.append("Normal Traffic")
                    else:
                        labels.append("Malicious Traffic")

                result_data = uploaded_data.copy()
                result_data["Prediction"] = labels

                normal_count = labels.count("Normal Traffic")
                attack_count = labels.count("Malicious Traffic")

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Records", len(result_data))
                col2.metric("Normal Records", normal_count)
                col3.metric("Malicious Records", attack_count)

                st.markdown("### Detection Results")
                st.dataframe(result_data, use_container_width=True)

                csv_file = result_data.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Detection Report",
                    data=csv_file,
                    file_name="netshield_ai_detection_report.csv",
                    mime="text/csv"
                )

    # --------------------------------------------------
    # Model evaluation page
    # --------------------------------------------------
if selected_page == "Model Evaluation":
        st.markdown('<div class="page-title">Model Evaluation</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Professional comparison of trained machine learning algorithms.</div>',
            unsafe_allow_html=True
        )

        result_table = build_result_table()
        st.dataframe(result_table, use_container_width=True)

        col1, col2 = st.columns([1.1, 1])

        with col1:
            show_accuracy_chart()

        with col2:
            show_confusion_matrix()

        show_radar_chart()

    # --------------------------------------------------
    # Documentation page
    # --------------------------------------------------
if selected_page == "Documentation":
        st.markdown('<div class="page-title">Project Documentation</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Academic overview of the IDS workflow, algorithms, and security scope.</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            """
            ### Project Title

            **NetShield AI: Machine Learning Based Intrusion Detection System**

            ### Objective

            The objective of this project is to design and implement a machine learning based Intrusion Detection System
            that classifies network traffic as normal or malicious.

            ### Machine Learning Pipeline

            - Dataset loading using NSL-KDD
            - Data preprocessing and cleaning
            - Binary attack label conversion
            - Categorical feature encoding
            - StandardScaler-based feature scaling
            - Multiple algorithm training
            - Model performance comparison
            - Best model selection
            - Single and batch traffic prediction
            - Downloadable detection report generation

            ### Algorithms Used

            - Decision Tree
            - Random Forest
            - Logistic Regression
            - K-Nearest Neighbors

            ### Security Scope

            This project is designed only for academic learning, defensive cybersecurity demonstration,
            and network traffic classification research.
            """
        )