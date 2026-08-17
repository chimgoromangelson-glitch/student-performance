"""
Student Performance AI
An AI-powered secondary school student performance and
early intervention dashboard.
"""

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "student_performance_best_model.pkl"
DATA_PATH = BASE_DIR / "abia_student_performance_dataset-2.csv"


# ============================================================
# DESIGN SYSTEM — COLORS
# ============================================================
# Centralizing the palette keeps every chart, card, and status
# badge visually consistent across the whole app.

COLORS = {
    "bg": "#0B1220",             # page background (deep navy)
    "bg_gradient_end": "#101B30",
    "primary": "#3B82F6",        # bright academic blue
    "primary_dark": "#0F2A4D",
    "primary_light": "#60A5FA",
    "accent": "#F2B84B",         # warm gold accent
    "surface": "#141F36",        # card surface
    "surface_alt": "#101A2E",    # sidebar / alt surface
    "border": "#24314D",
    "text": "#EDF2F7",
    "text_muted": "#93A1B8",
    "risk": "#F87171",           # At-Risk
    "average": "#FBBF24",        # Average
    "good": "#34D399",           # Good
    "excellent": "#60A5FA",      # Excellent
}

PERFORMANCE_COLORS = {
    "At-Risk": COLORS["risk"],
    "Average": COLORS["average"],
    "Good": COLORS["good"],
    "Excellent": COLORS["excellent"],
}

PERFORMANCE_ORDER = ["At-Risk", "Average", "Good", "Excellent"]

CHART_FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", color=COLORS["text"])


def style_chart(fig, height=430, show_legend=False):
    """Apply one consistent dark-mode visual theme to every Plotly chart in the app."""
    fig.update_layout(
        height=height,
        showlegend=show_legend,
        font=CHART_FONT,
        title_font=dict(size=18, color=COLORS["text"]),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=60, b=10),
        xaxis=dict(showgrid=False, linecolor=COLORS["border"], color=COLORS["text_muted"]),
        yaxis=dict(showgrid=True, gridcolor=COLORS["border"], zeroline=False, color=COLORS["text_muted"]),
        legend=dict(font=dict(color=COLORS["text"])),
        hoverlabel=dict(bgcolor=COLORS["surface"], font=dict(color=COLORS["text"])),
    )
    return fig


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    f"""
    <style>

    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif !important;
    }}

    /* ---------- Force a real dark surface everywhere ----------
       Explicit backgrounds/text colors so the app renders correctly
       even if a browser tries to auto-invert a "light" page. */

    html, body {{
        background-color: {COLORS['bg']} !important;
    }}

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
        background: linear-gradient(160deg, {COLORS['bg']} 0%, {COLORS['bg_gradient_end']} 100%) !important;
        color: {COLORS['text']} !important;
    }}

    [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    .main {{
        padding-top: 1rem;
    }}

    .block-container {{
        padding-top: 1.5rem;
        max-width: 1300px;
    }}

    /* Default text elements */
    .stApp p, .stApp span, .stApp label, .stApp li,
    .stApp .stMarkdown, .stApp .stCaption, .stApp h1,
    .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {{
        color: {COLORS['text']} !important;
    }}

    .stApp .stCaption, .stApp small {{
        color: {COLORS['text_muted']} !important;
    }}

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {{
        background: {COLORS['surface_alt']} !important;
        border-right: 1px solid {COLORS['border']};
    }}

    section[data-testid="stSidebar"] * {{
        color: {COLORS['text']} !important;
    }}

    section[data-testid="stSidebar"] hr {{
        border-color: {COLORS['border']} !important;
    }}

    section[data-testid="stSidebar"] div[role="radiogroup"] {{
        gap: 2px;
    }}

    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        padding: 10px 12px;
        border-radius: 10px;
        margin-bottom: 3px;
        transition: background-color 0.15s ease;
    }}

    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
        background-color: rgba(59, 130, 246, 0.12);
    }}

    section[data-testid="stSidebar"] div[role="radiogroup"] label div p {{
        font-size: 15.5px !important;
        font-weight: 600 !important;
    }}

    /* ---------- Hero header ---------- */
    .app-hero {{
        background: linear-gradient(135deg, {COLORS['primary_dark']} 0%, {COLORS['primary']} 100%);
        border-radius: 18px;
        padding: 32px 36px;
        margin-bottom: 28px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }}

    .dashboard-title {{
        font-size: 34px;
        font-weight: 800;
        color: #FFFFFF !important;
        margin-bottom: 6px;
    }}

    .dashboard-subtitle {{
        font-size: 15.5px;
        color: rgba(255, 255, 255, 0.85) !important;
        margin-bottom: 0;
    }}

    /* ---------- Section headers ---------- */
    .section-title {{
        font-size: 22px;
        font-weight: 700;
        color: {COLORS['text']} !important;
        margin-top: 8px;
        margin-bottom: 14px;
        padding-bottom: 8px;
        border-bottom: 2px solid {COLORS['border']};
    }}

    .subsection-title {{
        font-size: 17px;
        font-weight: 700;
        color: {COLORS['primary_light']} !important;
        margin-top: 4px;
        margin-bottom: 10px;
        letter-spacing: 0.2px;
    }}

    /* ---------- Cards ---------- */
    .info-card {{
        padding: 22px 24px;
        border-radius: 14px;
        border: 1px solid {COLORS['border']};
        background: {COLORS['surface']};
        margin-bottom: 16px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }}

    .info-card, .info-card * {{
        color: {COLORS['text']} !important;
    }}

    .result-card {{
        padding: 26px 28px;
        border-radius: 16px;
        border: 1px solid {COLORS['border']};
        background: {COLORS['surface']};
        margin-top: 18px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.3);
    }}

    .badge {{
        display: inline-block;
        padding: 7px 18px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 15px;
        color: #0B1220 !important;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
    }}

    .small-text {{
        font-size: 13.5px;
        color: {COLORS['text_muted']} !important;
    }}

    /* ---------- Metrics ---------- */
    div[data-testid="stMetric"] {{
        background: {COLORS['surface']} !important;
        border: 1px solid {COLORS['border']};
        border-left: 3px solid {COLORS['primary']};
        border-radius: 14px;
        padding: 16px 18px 12px 18px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    }}

    div[data-testid="stMetricLabel"] * {{
        color: {COLORS['text_muted']} !important;
        font-weight: 600 !important;
    }}

    div[data-testid="stMetricValue"] * {{
        color: {COLORS['text']} !important;
        font-weight: 800 !important;
    }}

    /* ---------- Buttons ---------- */
    button[kind="primary"] {{
        border-radius: 10px !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, {COLORS['primary']} 0%, {COLORS['primary_light']} 100%) !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.35) !important;
    }}

    /* ---------- Expander, dataframe, inputs polish ---------- */
    div[data-testid="stExpander"] {{
        background: {COLORS['surface']} !important;
        border: 1px solid {COLORS['border']} !important;
        border-radius: 12px !important;
    }}

    div[data-testid="stExpander"] summary {{
        color: {COLORS['text']} !important;
    }}

    hr {{
        border-color: {COLORS['border']} !important;
    }}

    ::-webkit-scrollbar {{
        width: 10px;
        height: 10px;
    }}

    ::-webkit-scrollbar-track {{
        background: {COLORS['bg']};
    }}

    ::-webkit-scrollbar-thumb {{
        background: {COLORS['border']};
        border-radius: 8px;
    }}

    </style>
    """,
    unsafe_allow_html=True,
)


def hero(title, subtitle):
    """Render the consistent page-header banner used across every tab."""
    st.markdown(
        f"""
        <div class="app-hero">
            <div class="dashboard-title">{title}</div>
            <div class="dashboard-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def performance_badge(label):
    color = PERFORMANCE_COLORS.get(label, COLORS["primary"])
    icon = {"At-Risk": "⚠️", "Average": "📘", "Good": "✅", "Excellent": "🌟"}.get(label, "🎓")
    st.markdown(
        f"""
        <span class="badge" style="background:{color};">{icon} {label}</span>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# ENCODING MAPS
# Defined once and reused everywhere (training preprocessing,
# the prediction form, and chart ordering) so there is a single
# source of truth for every category-to-number mapping.
# ============================================================

BINARY_COLS = [
    "Gender",
    "Has_Electricity_at_Home",
    "Has_Internet_Access",
    "Has_Textbooks",
    "Extra_Tutorial",
    "Extracurricular_Participation",
]

BINARY_MAP = {"No": 0, "Yes": 1, "Male": 0, "Female": 1}

OCCUPATION_MAP = {
    "Farming": 0,
    "Trading": 1,
    "Civil Servant": 2,
    "Professional": 3,
    "Artisan": 4,
    "Unemployed": 5,
}

INCOME_MAP = {"Low": 0, "Medium": 1, "High": 2}

EDUCATION_MAP = {
    "No Formal": 0,
    "Primary": 1,
    "Secondary": 2,
    "Tertiary": 3,
    "Postgraduate": 4,
}

CLASS_MAP = {"JSS1": 0, "JSS2": 1, "JSS3": 2, "SS1": 3, "SS2": 4, "SS3": 5}

LOCALITY_MAP = {"Rural": 0, "Urban": 1}

SCHOOL_TYPE_MAP = {"Public": 0, "Private": 1}

PERFORMANCE_MAP = {"At-Risk": 0, "Average": 1, "Good": 2, "Excellent": 3}
REVERSE_PERFORMANCE_MAP = {v: k for k, v in PERFORMANCE_MAP.items()}

LGA_OPTIONS = [
    "Umu Nneochi", "Aba North", "Isiala Ngwa North", "Umuahia North",
    "Ukwa West", "Ikwuano", "Osisioma", "Umuahia South", "Ugwunagbo",
    "Bende", "Arochukwu", "Isuikwuato", "Ohafia", "Ukwa East",
    "Obi Ngwa", "Aba South", "Isiala Ngwa South",
]


# ============================================================
# LOAD MODEL & DATA
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def prepare_training_preprocessing():
    """Recreate the exact notebook preprocessing so the saved scaler and
    LGA frequency table used at prediction time match training time."""

    df = pd.read_csv(DATA_PATH)

    # Missing values
    numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in numerical_cols:
        df[col] = df[col].fillna(df[col].median())

    categorical_cols = df.select_dtypes(include="object").columns
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Drop unnecessary columns
    df.drop(columns=["Student_ID", "Current_Term_Average"], inplace=True)

    # Encodings
    for col in BINARY_COLS:
        df[col] = df[col].map(BINARY_MAP)

    df["Parent_Occupation"] = df["Parent_Occupation"].map(OCCUPATION_MAP)
    df["Family_Income_Level"] = df["Family_Income_Level"].map(INCOME_MAP)
    df["Parent_Education_Level"] = df["Parent_Education_Level"].map(EDUCATION_MAP)
    df["Class_Level"] = df["Class_Level"].map(CLASS_MAP)
    df["Locality"] = df["Locality"].map(LOCALITY_MAP)
    df["School_Type"] = df["School_Type"].map(SCHOOL_TYPE_MAP)

    lga_frequency = df["LGA"].value_counts(normalize=True)
    df["LGA"] = df["LGA"].map(lga_frequency)

    df["Performance_Category"] = df["Performance_Category"].map(PERFORMANCE_MAP)

    X = df.drop("Performance_Category", axis=1)
    y = df["Performance_Category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    scaler.fit(X_train)

    feature_names = X.columns.tolist()

    return scaler, lga_frequency, feature_names


try:
    model = load_model()
    dashboard_data = load_data()
    scaler, lga_frequency, feature_names = prepare_training_preprocessing()
except Exception as error:
    st.error(f"Could not load the application files: {error}")
    st.stop()

model_name = type(model).__name__
number_features = len(feature_names)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 🎓 Student Performance AI")
    st.caption("AI-powered secondary school student performance and early intervention system.")

    st.divider()
    st.markdown("### 🧭 Navigation")

    page = st.radio(
        "Select a page",
        [
            "🏠 Dashboard",
            "🔮 Predict Student",
            "📊 Student Analytics",
            "🚨 Early Intervention",
            "🤖 Model Performance",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### 🤖 Model")
    st.write(f"**Algorithm:** {model_name}")
    st.write(f"**Features:** {number_features}")
    st.write("**Target:** Performance Category")

    st.divider()
    st.caption("Built with Python, Scikit-learn and Streamlit")


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    hero(
        "🎓 Student Performance Dashboard",
        "Overview of secondary school student performance and early intervention indicators.",
    )

    total_students = len(dashboard_data)
    average_attendance = dashboard_data["Attendance_Rate_Percent"].mean()
    average_study_hours = dashboard_data["Study_Hours_Per_Day"].mean()
    average_motivation = dashboard_data["Motivation_Score"].mean()
    at_risk_students = dashboard_data["Performance_Category"].eq("At-Risk").sum()

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("👨‍🎓 Total Students", f"{total_students:,}")
    col2.metric("⚠️ At-Risk", f"{at_risk_students:,}")
    col3.metric("📅 Avg Attendance", f"{average_attendance:.1f}%")
    col4.metric("📚 Avg Study Hours", f"{average_study_hours:.1f}")
    col5.metric("💪 Avg Motivation", f"{average_motivation:.1f}")

    st.write("")
    section("📊 Performance Distribution")

    performance_counts = (
        dashboard_data["Performance_Category"]
        .value_counts()
        .reindex(PERFORMANCE_ORDER, fill_value=0)
        .reset_index()
    )
    performance_counts.columns = ["Performance Category", "Number of Students"]

    fig = px.bar(
        performance_counts,
        x="Performance Category",
        y="Number of Students",
        color="Performance Category",
        color_discrete_map=PERFORMANCE_COLORS,
        text="Number of Students",
        title="Student Performance Categories",
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(style_chart(fig), use_container_width=True)

    section("📈 Performance Summary")

    summary = (
        dashboard_data.groupby("Performance_Category")[
            [
                "Attendance_Rate_Percent",
                "Study_Hours_Per_Day",
                "Motivation_Score",
                "Assignment_Completion_Rate_Percent",
                "Continuous_Assessment_Score",
                "Previous_Term_Average",
            ]
        ]
        .mean()
        .round(2)
        .reindex(PERFORMANCE_ORDER)
    )
    st.dataframe(summary, use_container_width=True)

    section("🚨 At-Risk Student Overview")

    at_risk_df = dashboard_data[dashboard_data["Performance_Category"] == "At-Risk"]
    st.markdown(
        f"""
        <div class="info-card">
        There are <strong>{len(at_risk_df):,}</strong> students currently classified as
        <span class="badge" style="background:{COLORS['risk']};">At-Risk</span> in the dataset.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PREDICT STUDENT
# ============================================================

elif page == "🔮 Predict Student":

    hero(
        "🔮 Predict Student Performance",
        "Enter the student's information below to generate an AI-powered performance prediction.",
    )

    st.markdown('<div class="subsection-title">👤 Student Information</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=10, max_value=25, value=15, step=1)
        gender = st.selectbox("Gender", ["Male", "Female"])
        lga = st.selectbox("LGA", LGA_OPTIONS)
        class_level = st.selectbox("Class Level", list(CLASS_MAP.keys()))
        school_type = st.selectbox("School Type", list(SCHOOL_TYPE_MAP.keys()))

    with col2:
        locality = st.selectbox("Locality", list(LOCALITY_MAP.keys()))
        family_income = st.selectbox("Family Income Level", list(INCOME_MAP.keys()))
        parent_education = st.selectbox("Parent Education Level", ["Primary", "Secondary", "Tertiary"])
        parent_occupation = st.selectbox("Parent Occupation", list(OCCUPATION_MAP.keys()))
        siblings = st.number_input("Number of Siblings", min_value=0, max_value=20, value=2)

    with col3:
        distance = st.number_input("Distance to School (km)", min_value=0.0, max_value=100.0, value=3.0, step=0.1)
        electricity = st.selectbox("Electricity at Home", ["No", "Yes"])
        internet = st.selectbox("Internet Access", ["No", "Yes"])
        textbooks = st.selectbox("Has Textbooks", ["No", "Yes"])
        class_size = st.number_input("Class Size", min_value=1, max_value=100, value=40)

    st.markdown('<div class="subsection-title">📚 Academic Information</div>', unsafe_allow_html=True)

    col4, col5, col6 = st.columns(3)

    with col4:
        teacher_ratio = st.number_input("Teacher-Student Ratio", min_value=1.0, max_value=100.0, value=25.0, step=0.1)
        attendance = st.number_input("Attendance Rate (%)", min_value=0.0, max_value=100.0, value=80.0, step=0.1)
        study_hours = st.number_input("Study Hours Per Day", min_value=0.0, max_value=15.0, value=2.0, step=0.1)

    with col5:
        extra_tutorial = st.selectbox("Extra Tutorial", ["No", "Yes"])
        extracurricular = st.selectbox("Extracurricular Participation", ["No", "Yes"])
        parental_involvement = st.number_input("Parental Involvement Score", min_value=0, max_value=10, value=5)
        motivation = st.number_input("Motivation Score", min_value=0, max_value=10, value=5)

    with col6:
        assignment_completion = st.number_input("Assignment Completion Rate (%)", min_value=0.0, max_value=100.0, value=70.0, step=0.1)
        continuous_assessment = st.number_input("Continuous Assessment Score", min_value=0.0, max_value=100.0, value=25.0, step=0.1)
        previous_average = st.number_input("Previous Term Average", min_value=0.0, max_value=100.0, value=60.0, step=0.1)

    st.divider()

    predict_button = st.button("🔮 Predict Student Performance", use_container_width=True, type="primary")

    if predict_button:
        try:
            student = pd.DataFrame([{
                "Age": age,
                "Gender": gender,
                "LGA": lga,
                "Class_Level": class_level,
                "School_Type": school_type,
                "Locality": locality,
                "Family_Income_Level": family_income,
                "Parent_Education_Level": parent_education,
                "Parent_Occupation": parent_occupation,
                "Number_of_Siblings": siblings,
                "Distance_to_School_km": distance,
                "Has_Electricity_at_Home": electricity,
                "Has_Internet_Access": internet,
                "Has_Textbooks": textbooks,
                "Class_Size": class_size,
                "Teacher_Student_Ratio": teacher_ratio,
                "Attendance_Rate_Percent": attendance,
                "Study_Hours_Per_Day": study_hours,
                "Extra_Tutorial": extra_tutorial,
                "Extracurricular_Participation": extracurricular,
                "Parental_Involvement_Score": parental_involvement,
                "Motivation_Score": motivation,
                "Assignment_Completion_Rate_Percent": assignment_completion,
                "Continuous_Assessment_Score": continuous_assessment,
                "Previous_Term_Average": previous_average,
            }])

            for col in BINARY_COLS:
                student[col] = student[col].map(BINARY_MAP)

            student["Parent_Occupation"] = student["Parent_Occupation"].map(OCCUPATION_MAP)
            student["Family_Income_Level"] = student["Family_Income_Level"].map(INCOME_MAP)
            student["Parent_Education_Level"] = student["Parent_Education_Level"].map(EDUCATION_MAP)
            student["Class_Level"] = student["Class_Level"].map(CLASS_MAP)
            student["Locality"] = student["Locality"].map(LOCALITY_MAP)
            student["School_Type"] = student["School_Type"].map(SCHOOL_TYPE_MAP)
            student["LGA"] = student["LGA"].map(lga_frequency)

            if student["LGA"].isna().any():
                st.error("The selected LGA was not found in the training data.")
                st.stop()

            student = student[feature_names]
            student_scaled = scaler.transform(student)

            prediction = model.predict(student_scaled)[0]
            prediction_label = REVERSE_PERFORMANCE_MAP[int(prediction)]

            st.session_state["last_prediction"] = prediction_label
            st.session_state["last_student"] = student.copy()
            st.session_state["last_raw_student"] = {
                "Age": age,
                "Gender": gender,
                "LGA": lga,
                "Class Level": class_level,
                "School Type": school_type,
                "Locality": locality,
                "Family Income": family_income,
                "Parent Education": parent_education,
                "Parent Occupation": parent_occupation,
                "Attendance": attendance,
                "Study Hours": study_hours,
                "Motivation": motivation,
                "Assignment Completion": assignment_completion,
                "Continuous Assessment": continuous_assessment,
                "Previous Average": previous_average,
                "Parental Involvement": parental_involvement,
            }

            st.divider()
            st.markdown('<div class="subsection-title">🎯 Prediction Result</div>', unsafe_allow_html=True)

            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            performance_badge(prediction_label)
            st.markdown('</div>', unsafe_allow_html=True)

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(student_scaled)[0]
                probability_df = pd.DataFrame({
                    "Performance Category": PERFORMANCE_ORDER,
                    "Probability": probabilities,
                })

                st.markdown('<div class="subsection-title">📈 Prediction Probabilities</div>', unsafe_allow_html=True)

                fig_probability = px.bar(
                    probability_df,
                    x="Performance Category",
                    y="Probability",
                    color="Performance Category",
                    color_discrete_map=PERFORMANCE_COLORS,
                    text=probability_df["Probability"].map(lambda x: f"{x:.1%}"),
                    title="Model Prediction Probability",
                )
                fig_probability.update_yaxes(tickformat=".0%")
                fig_probability.update_traces(textposition="outside")
                st.plotly_chart(style_chart(fig_probability), use_container_width=True)

            with st.expander("👁️ View Student Information"):
                st.dataframe(
                    pd.DataFrame([st.session_state["last_raw_student"]]).T.rename(columns={0: "Value"}),
                    use_container_width=True,
                )

        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")


# ============================================================
# STUDENT ANALYTICS
# ============================================================

elif page == "📊 Student Analytics":

    hero(
        "📊 Student Analytics",
        "Explore important academic indicators across the four performance categories.",
    )

    analytics_specs = [
        ("Attendance_Rate_Percent", "Average Attendance Rate", " Attendance by Performance Category", "%{text:.1f}%"),
        ("Study_Hours_Per_Day", "Average Study Hours Per Day", "📚 Study Hours by Performance Category", "%{text:.2f}"),
        ("Motivation_Score", "Average Motivation Score", " Motivation by Performance Category", "%{text:.2f}"),
        ("Assignment_Completion_Rate_Percent", "Average Assignment Completion Rate", "📝 Assignment Completion", "%{text:.1f}%"),
        ("Continuous_Assessment_Score", "Average Continuous Assessment Score", "📝 Continuous Assessment", "%{text:.2f}"),
    ]

    for column, chart_title, header, text_template in analytics_specs:
        st.markdown(f'<div class="subsection-title">{header}</div>', unsafe_allow_html=True)

        grouped = (
            dashboard_data.groupby("Performance_Category")[column]
            .mean()
            .reindex(PERFORMANCE_ORDER)
            .reset_index()
        )

        fig = px.bar(
            grouped,
            x="Performance_Category",
            y=column,
            color="Performance_Category",
            color_discrete_map=PERFORMANCE_COLORS,
            text=column,
            title=chart_title,
        )
        fig.update_traces(texttemplate=text_template, textposition="outside")
        st.plotly_chart(style_chart(fig), use_container_width=True)


# ============================================================
# EARLY INTERVENTION
# ============================================================

elif page == "🚨 Early Intervention":

    hero(
        "🚨 Early Intervention Centre",
        "Use the latest prediction to identify student support needs.",
    )

    if "last_prediction" not in st.session_state:
        st.info(
            "No prediction has been generated yet. Go to **🔮 Predict Student**, "
            "enter student information and generate a prediction."
        )

    else:
        prediction = st.session_state["last_prediction"]
        student = st.session_state["last_raw_student"]

        st.markdown('<div class="subsection-title">🎯 Latest Prediction</div>', unsafe_allow_html=True)
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        performance_badge(prediction)
        st.markdown('</div>', unsafe_allow_html=True)

        st.divider()
        section("🔎 Student Support Indicators")

        indicators = []
        if student["Attendance"] < 70:
            indicators.append("Low attendance rate")
        if student["Study Hours"] < 2:
            indicators.append("Low study hours")
        if student["Assignment Completion"] < 60:
            indicators.append("Low assignment completion")
        if student["Previous Average"] < 50:
            indicators.append("Low previous-term average")
        if student["Motivation"] < 5:
            indicators.append("Low motivation score")
        if student["Parental Involvement"] < 5:
            indicators.append("Low parental involvement score")

        if len(indicators) == 0:
            st.success("No major support indicator was triggered by the entered values.")
        else:
            for indicator in indicators:
                st.warning(f"⚠️ {indicator}")

        st.divider()
        section("💡 Recommended Support")

        if prediction == "At-Risk":
            recommendations = [
                ("1. Academic Monitoring", "Monitor the student's academic progress more closely."),
                ("2. Additional Academic Support", "Consider additional tutorials, revision activities and teacher support."),
                ("3. Attendance Monitoring", "Monitor attendance and investigate persistent absence where necessary."),
                ("4. Parent/Guardian Engagement", "Encourage communication between teachers and parents or guardians."),
                ("5. Study and Assignment Support", "Encourage consistent study habits and completion of assignments."),
            ]
            for title, description in recommendations:
                st.markdown(f"**{title}**")
                st.write(description)

        elif prediction == "Average":
            st.info(
                "The student may benefit from continued academic monitoring and "
                "targeted support in areas where performance is weaker."
            )

        else:
            st.success(
                "The student is not currently predicted to be At-Risk. "
                "Continue normal academic monitoring and support."
            )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "🤖 Model Performance":

    hero(
        "🤖 Model Performance",
        "Performance of the machine-learning models evaluated in your Jupyter notebook.",
    )

    section("🏆 Selected Best Model")

    col1, col2, col3 = st.columns(3)
    col1.metric("Model", "Logistic Regression")
    col2.metric("Test Accuracy", "73.25%")
    col3.metric("ROC-AUC", "90.87%")

    col4, col5, col6 = st.columns(3)
    col4.metric("Precision", "73.34%")
    col5.metric("Recall", "73.25%")
    col6.metric("F1 Score", "73.23%")

    section("📊 Model Comparison")

    results = pd.DataFrame({
        "Model": ["Logistic Regression", "SVM", "Naive Bayes", "Random Forest", "Decision Tree", "KNN"],
        "Train Accuracy": [0.766250, 0.896250, 0.662500, 0.972500, 0.891875, 0.594375],
        "Test Accuracy": [0.7325, 0.6775, 0.6325, 0.6025, 0.5550, 0.5400],
        "Precision": [0.733413, 0.688056, 0.641052, 0.618231, 0.552811, 0.606088],
        "Recall": [0.7325, 0.6775, 0.6325, 0.6025, 0.5550, 0.5400],
        "F1 Score": [0.732302, 0.677953, 0.632421, 0.591161, 0.552704, 0.516561],
        "ROC-AUC": [0.908694, 0.883515, 0.838747, 0.840235, 0.710018, 0.765381],
        "Macro F1": [0.739049, 0.679339, 0.638273, 0.566099, 0.553917, 0.481232],
    })

    st.dataframe(
        results.style.format({
            "Train Accuracy": "{:.2%}",
            "Test Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC-AUC": "{:.2%}",
            "Macro F1": "{:.2%}",
        }),
        use_container_width=True,
    )

    section("📈 Test Accuracy Comparison")
    accuracy_chart = px.bar(
        results, x="Model", y="Test Accuracy", text="Test Accuracy",
        title="Test Accuracy of Classification Models",
        color_discrete_sequence=[COLORS["primary"]],
    )
    accuracy_chart.update_traces(texttemplate="%{text:.1%}", textposition="outside")
    st.plotly_chart(style_chart(accuracy_chart), use_container_width=True)

    section("📈 ROC-AUC Comparison")
    roc_chart = px.bar(
        results, x="Model", y="ROC-AUC", text="ROC-AUC",
        title="ROC-AUC of Classification Models",
        color_discrete_sequence=[COLORS["accent"]],
    )
    roc_chart.update_traces(texttemplate="%{text:.1%}", textposition="outside")
    st.plotly_chart(style_chart(roc_chart), use_container_width=True)

    section("🔍 Feature Contribution Analysis")

    if hasattr(model, "coef_"):
        coefficient_strength = np.abs(model.coef_).mean(axis=0)

        feature_importance = pd.DataFrame({
            "Feature": feature_names,
            "Mean Absolute Coefficient": coefficient_strength,
        })

        feature_importance = (
            feature_importance
            .sort_values("Mean Absolute Coefficient", ascending=False)
            .head(10)
            .sort_values("Mean Absolute Coefficient")
        )

        importance_chart = px.bar(
            feature_importance,
            x="Mean Absolute Coefficient",
            y="Feature",
            orientation="h",
            title="Top 10 Features by Logistic Regression Coefficient Strength",
            color_discrete_sequence=[COLORS["primary"]],
        )
        st.plotly_chart(style_chart(importance_chart, height=460), use_container_width=True)

        st.info(
            "This chart shows the average absolute Logistic Regression coefficient "
            "magnitude across the four performance classes. A larger value indicates "
            "a stronger model coefficient magnitude; it does not by itself prove that "
            "the feature causes better or worse student performance."
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption(
    "🎓 AI-Powered Secondary School Student Performance and Early Intervention System | Built with Streamlit"
)
