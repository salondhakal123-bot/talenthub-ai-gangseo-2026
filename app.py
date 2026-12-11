
import re
from datetime import datetime

import pandas as pd
import streamlit as st
from PyPDF2 import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# TALENTHUB AI
# Smart Resume & Job Matching System
# Academic Capstone Project
# ============================================================


# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="TalentHub AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


# 2. PROFESSIONAL DESIGN - NAVY & CREAM THEME

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #FFF8E8;
    color: #243B53;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #17334F;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Sidebar radio navigation */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #FFFFFF !important;
}

/* Main headings */
.brand-title {
    color: #243B53 !important;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 5px;
}

.brand-subtitle {
    color: #64748B !important;
    font-size: 17px;
    margin-bottom: 22px;
}

h1, h2, h3 {
    color: #243B53 !important;
}

/* General text */
.stApp p {
    color: #475569;
}

/* Dashboard metric cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E7E1D5;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 3px 10px rgba(23, 51, 79, 0.06);
}

div[data-testid="stMetricValue"] {
    color: #17334F !important;
    font-weight: 800;
}

div[data-testid="stMetricLabel"] {
    color: #526477 !important;
}

/* Buttons */
div.stButton > button,
div.stDownloadButton > button {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 43px;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background-color: #1D4ED8;
    color: #FFFFFF;
    border: none;
}

/* Information panels */
.info-panel {
    background-color: #FFFFFF;
    border: 1px solid #E7E1D5;
    border-left: 5px solid #2563EB;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
}

/* Muted text */
.small-muted {
    color: #64748B !important;
    font-size: 14px;
}

/* Input fields */
.stTextInput input,
.stTextArea textarea {
    background-color: #FFFFFF;
    color: #243B53;
    border-radius: 9px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border-radius: 12px;
    padding: 10px;
}

/* Tables */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border-radius: 10px;
}

/* Progress bar */
.stProgress > div > div > div > div {
    background-color: #0D9488;
}

/* Divider */
hr {
    border-color: #E7E1D5;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border-radius: 10px;
    border: 1px solid #E7E1D5;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. SKILLS DATABASE
# ============================================================

SKILLS = [
    "python",
    "java",
    "c++",
    "c#",
    "sql",
    "excel",
    "power bi",
    "tableau",
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "data analysis",
    "data analytics",
    "data visualization",
    "data cleaning",
    "statistics",
    "communication",
    "teamwork",
    "problem solving",
    "leadership",
    "project management",
    "html",
    "css",
    "javascript",
    "react",
    "django",
    "flask",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "data science",
    "database management",
    "critical thinking",
    "time management",
    "git",
    "linux",
    "cloud computing",
    "aws",
    "azure",
    "customer service",
    "sales",
    "marketing"
]


# ============================================================
# 4. SESSION STORAGE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# ============================================================
# 5. RESUME TEXT EXTRACTION
# ============================================================

def extract_resume_text(uploaded_file):

    filename = uploaded_file.name.lower()

    try:

        if filename.endswith(".pdf"):

            reader = PdfReader(uploaded_file)

            pages = []

            for page in reader.pages:
                pages.append(page.extract_text() or "")

            text = "\n".join(pages)

        elif filename.endswith(".docx"):

            document = Document(uploaded_file)

            parts = [
                paragraph.text
                for paragraph in document.paragraphs
            ]

            # Extract text from tables too
            for table in document.tables:

                for row in table.rows:

                    parts.append(
                        " ".join(
                            cell.text for cell in row.cells
                        )
                    )

            text = "\n".join(parts)

        elif filename.endswith(".txt"):

            text = uploaded_file.getvalue().decode(
                "utf-8",
                errors="ignore"
            )

        else:

            return ""

        return text.strip()

    except Exception as error:

        st.error(f"Resume extraction error: {error}")

        return ""


# ============================================================
# 6. SKILL IDENTIFICATION
# ============================================================

def find_skills(text):

    normalized_text = text.lower()

    found = []

    for skill in SKILLS:

        pattern = (
            r"(?<!\w)"
            + re.escape(skill)
            + r"(?!\w)"
        )

        if re.search(pattern, normalized_text):

            found.append(skill)

    return sorted(found)


# ============================================================
# 7. TF-IDF AND COSINE SIMILARITY
# ============================================================

def calculate_similarity(resume_text, job_description):

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000
    )

    vectors = vectorizer.fit_transform([
        resume_text,
        job_description
    ])

    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0]

    return round(float(similarity) * 100, 1)


# ============================================================
# 8. COMPLETE RESUME ANALYSIS
# ============================================================

def analyze_resume(resume_text, job_description):

    if len(resume_text.split()) < 5:

        raise ValueError(
            "The resume contains too little readable text. "
            "Please upload another resume."
        )

    if len(job_description.split()) < 5:

        raise ValueError(
            "Please enter a detailed job description."
        )

    try:

        score = calculate_similarity(
            resume_text,
            job_description
        )

    except ValueError:

        raise ValueError(
            "Unable to compare the documents. "
            "Please check the text and try again."
        )

    resume_skills = find_skills(resume_text)

    job_skills = find_skills(job_description)

    matched_skills = [
        skill
        for skill in job_skills
        if skill in resume_skills
    ]

    missing_skills = [
        skill
        for skill in job_skills
        if skill not in resume_skills
    ]

    return {

        "score": score,

        "resume_skills": resume_skills,

        "job_skills": job_skills,

        "matched": matched_skills,

        "missing": missing_skills,

        "resume_word_count": len(
            resume_text.split()
        ),

        "job_word_count": len(
            job_description.split()
        )

    }


# ============================================================
# 9. CSV REPORT GENERATION
# ============================================================

def make_csv(history):

    rows = []

    for item in history:

        rows.append({

            "Date and Time": item["date"],

            "Candidate": item["candidate"],

            "Resume File": item["filename"],

            "Similarity Score (%)": item["score"],

            "Matched Skills": ", ".join(
                item["matched"]
            ),

            "Missing Skills": ", ".join(
                item["missing"]
            )

        })

    return pd.DataFrame(rows).to_csv(
        index=False
    ).encode("utf-8-sig")


# ============================================================
# 10. PAGE HEADER
# ============================================================

def show_page_header(title, subtitle):

    st.markdown(
        f'<div class="brand-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="brand-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 11. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("# 🎯 TalentHub AI")

    st.caption("SMART RECRUITMENT PLATFORM")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard",
            "Resume Analyzer",
            "Analysis History",
            "About Project"
        ]
    )

    st.divider()

    st.caption("WHERE TALENT MEETS OPPORTUNITY")

    st.caption("Academic Capstone Project")


# ============================================================
# PAGE 1: PROFESSIONAL DASHBOARD
# ============================================================

if page == "Dashboard":

    show_page_header(
        "Welcome to TalentHub AI",
        "Smart Resume & Job Matching Platform"
    )

    st.write(
        "Analyze resumes, identify skills, "
        "and discover candidate compatibility."
    )

    st.divider()

    history = st.session_state.history

    total_analyses = len(history)

    average_score = (

        round(
            sum(
                item["score"]
                for item in history
            ) / total_analyses,
            1
        )

        if total_analyses > 0 else 0

    )

    total_matched = sum(
        len(item["matched"])
        for item in history
    )

    # Dashboard statistics

    st.subheader("Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Resumes Analyzed",
        total_analyses
    )

    col2.metric(
        "Average Similarity",
        f"{average_score}%"
    )

    col3.metric(
        "Skills Database",
        len(SKILLS)
    )

    col4.metric(
        "Matched Skills",
        total_matched
    )

    st.write("")

    # Dashboard content

    left, right = st.columns(
        [1.15, 0.85],
        gap="large"
    )

    with left:

        st.subheader("How TalentHub AI Works")

        steps = [

            (
                "📄",
                "Upload Resume",
                "Upload PDF, DOCX or TXT documents."
            ),

            (
                "🧠",
                "AI Text Analysis",
                "Extract and process resume information."
            ),

            (
                "🎯",
                "Skills Matching",
                "Compare resume skills with job requirements."
            ),

            (
                "📊",
                "View Results",
                "Review similarity scores and skill gaps."
            )

        ]

        for icon, heading, description in steps:

            st.markdown(
                f"""
                <div class="info-panel">
                    <strong>{icon} &nbsp; {heading}</strong><br>
                    <span class="small-muted">
                        {description}
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )

    with right:

        st.subheader("Recent Activity")

        if history:

            recent = history[-5:][::-1]

            recent_df = pd.DataFrame([

                {
                    "Candidate": item["candidate"],

                    "Score": f'{item["score"]}%',

                    "Date": item["date"]
                }

                for item in recent

            ])

            st.dataframe(
                recent_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No analysis records yet. "
                "Start by uploading a candidate resume."
            )

    st.divider()

    st.subheader("Project Methodology")

    st.markdown(
        """
        **Resume + Job Description → Text Extraction →
        TF-IDF Vectorization → Cosine Similarity →
        Skills Identification → Matching Results**
        """
    )

    st.caption(
        "Dashboard statistics are based on analyses "
        "completed during the current session."
    )


# ============================================================
# PAGE 2: RESUME ANALYZER
# ============================================================

elif page == "Resume Analyzer":

    show_page_header(
        "Resume Analyzer",
        "Analyze candidate qualifications against job requirements."
    )

    st.info(
        "Supported file formats: PDF, DOCX and TXT. "
        "For PDF files, use text-based documents."
    )

    candidate_name = st.text_input(
        "Candidate Name",
        placeholder="Enter candidate name (optional)"
    )

    col_resume, col_job = st.columns(
        2,
        gap="large"
    )

    with col_resume:

        st.subheader("📄 Candidate Resume")

        uploaded_file = st.file_uploader(
            "Upload Resume",
            type=["pdf", "docx", "txt"]
        )

    with col_job:

        st.subheader("💼 Job Description")

        job_description = st.text_area(
            "Paste Job Description",
            height=260,
            placeholder=(
                "Example: We are looking for a Data Analyst "
                "with Python, SQL, Excel, Power BI, "
                "data visualization and communication skills..."
            )
        )

    st.write("")

    analyze_clicked = st.button(
        "🚀 Analyze Resume",
        type="primary",
        use_container_width=True
    )

    if analyze_clicked:

        if uploaded_file is None:

            st.warning(
                "Please upload a resume first."
            )

        elif not job_description.strip():

            st.warning(
                "Please enter a job description."
            )

        else:

            with st.spinner(
                "Analyzing candidate resume..."
            ):

                resume_text = extract_resume_text(
                    uploaded_file
                )

                if not resume_text:

                    st.error(
                        "No readable text was found in this resume."
                    )

                else:

                    try:

                        result = analyze_resume(
                            resume_text,
                            job_description.strip()
                        )

                        timestamp = datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )

                        display_name = (
                            candidate_name.strip()
                            if candidate_name.strip()
                            else "Unnamed Candidate"
                        )

                        record = {

                            "date": timestamp,

                            "candidate": display_name,

                            "filename": uploaded_file.name,

                            "score": result["score"],

                            "matched": result["matched"],

                            "missing": result["missing"],

                            "resume_skills": result["resume_skills"],

                            "job_skills": result["job_skills"],

                            "resume_word_count": result[
                                "resume_word_count"
                            ],

                            "job_word_count": result[
                                "job_word_count"
                            ],

                            "resume_text": resume_text

                        }

                        st.session_state.history.append(
                            record
                        )

                        st.session_state.latest_result = record

                    except ValueError as error:

                        st.error(str(error))

    # DISPLAY LATEST RESULTS

    result = st.session_state.latest_result

    if result is not None:

        st.divider()

        st.subheader("📊 Candidate Analysis Results")

        result1, result2, result3 = st.columns(3)

        result1.metric(
            "Text Similarity",
            f'{result["score"]}%'
        )

        result2.metric(
            "Matched Skills",
            len(result["matched"])
        )

        result3.metric(
            "Missing Skills",
            len(result["missing"])
        )

        # Similarity progress

        st.subheader("Overall Text Similarity")

        st.progress(
            int(round(result["score"])),
            text=f'{result["score"]}% similarity'
        )

        st.caption(
            "This score measures textual similarity using "
            "TF-IDF and cosine similarity. It is not a "
            "probability of employment."
        )

        st.divider()

        # Skill comparison

        skills_left, skills_right = st.columns(2)

        with skills_left:

            st.markdown("### ✅ Matched Skills")

            if result["matched"]:

                for skill in result["matched"]:

                    st.success(skill.title())

            else:

                st.info("No matched skills detected.")

        with skills_right:

            st.markdown("### ⚠️ Missing Skills")

            if result["missing"]:

                for skill in result["missing"]:

                    st.warning(skill.title())

            else:

                st.success(
                    "All identified job skills were found."
                )

        st.divider()

        # Visualization

        st.subheader("Skills Comparison Chart")

        comparison_data = pd.DataFrame(

            {
                "Skill Category": [
                    "Matched Skills",
                    "Missing Skills"
                ],

                "Number of Skills": [
                    len(result["matched"]),
                    len(result["missing"])
                ]
            }

        ).set_index("Skill Category")

        st.bar_chart(comparison_data)

        # Resume skill summary

        st.subheader("Candidate Skill Summary")

        if result["resume_skills"]:

            st.write(
                ", ".join(
                    skill.title()
                    for skill in result["resume_skills"]
                )
            )

        else:

            st.info(
                "No skills from the predefined database "
                "were identified in the resume."
            )

        # Recommendations

        st.subheader("💡 Skills Recommendations")

        if result["missing"]:

            st.write(
                "The following job-related skills were "
                "not detected in the uploaded resume:"
            )

            st.write(
                ", ".join(
                    skill.title()
                    for skill in result["missing"]
                )
            )

            st.info(
                "The candidate may consider developing these "
                "skills or highlighting relevant experience "
                "if already acquired."
            )

        else:

            st.success(
                "All identified job skills were detected "
                "in the resume."
            )

        # Extracted text

        with st.expander("View Extracted Resume Text"):

            st.text(
                result["resume_text"][:12000]
            )

            if len(result["resume_text"]) > 12000:

                st.caption(
                    "Preview limited to 12,000 characters."
                )

        # Candidate report

        report_text = f"""
================================================
              TALENTHUB AI
         CANDIDATE ANALYSIS REPORT
================================================

Candidate: {result['candidate']}

Resume File: {result['filename']}

Analysis Date: {result['date']}


TEXT SIMILARITY SCORE

{result['score']}%


MATCHED SKILLS

{', '.join(result['matched']) if result['matched'] else 'None detected'}


MISSING SKILLS

{', '.join(result['missing']) if result['missing'] else 'None detected'}


SKILLS FOUND IN RESUME

{', '.join(result['resume_skills']) if result['resume_skills'] else 'None detected'}


SKILLS FOUND IN JOB DESCRIPTION

{', '.join(result['job_skills']) if result['job_skills'] else 'None detected'}


METHODOLOGY

TF-IDF Vectorization
Cosine Similarity
Predefined Skills Database


IMPORTANT NOTE

The similarity score measures text similarity.
It is not a probability of employment or a
definitive measure of candidate quality.

================================================
          TALENTHUB AI - ACADEMIC PROJECT
================================================
"""

        st.download_button(
            "⬇️ Download Candidate Report",
            data=report_text.encode("utf-8"),
            file_name="TalentHub_Candidate_Report.txt",
            mime="text/plain"
        )


# ============================================================
# PAGE 3: ANALYSIS HISTORY
# ============================================================

elif page == "Analysis History":

    show_page_header(
        "Analysis History",
        "Review candidate analyses completed during this session."
    )

    history = st.session_state.history

    if not history:

        st.info(
            "No analysis history available yet. "
            "Complete an analysis first."
        )

    else:

        st.subheader(
            f"Total Analyses: {len(history)}"
        )

        history_df = pd.DataFrame([

            {

                "Date and Time": item["date"],

                "Candidate": item["candidate"],

                "Resume File": item["filename"],

                "Similarity Score (%)": item["score"],

                "Matched Skills": len(item["matched"]),

                "Missing Skills": len(item["missing"])

            }

            for item in history

        ])

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # CSV download

        st.download_button(
            "⬇️ Download Analysis History CSV",
            data=make_csv(history),
            file_name="TalentHub_Analysis_History.csv",
            mime="text/csv"
        )

        # Score visualization

        st.subheader("Candidate Similarity Comparison")

        score_df = pd.DataFrame({

            "Candidate": [
                item["candidate"]
                for item in history
            ],

            "Similarity Score (%)": [
                item["score"]
                for item in history
            ]

        })

        st.bar_chart(
            score_df.set_index("Candidate")
        )

        st.divider()

        # Clear history

        if st.button(
            "Clear Session History",
            type="secondary"
        ):

            st.session_state.history = []

            st.session_state.latest_result = None

            st.rerun()

    st.caption(
        "Analysis history is stored temporarily in the current "
        "session. It is not stored in a permanent database."
    )


# ============================================================
# PAGE 4: ABOUT PROJECT
# ============================================================

elif page == "About Project":

    show_page_header(
        "About TalentHub AI",
        "Smart Resume & Job Matching Platform"
    )

    # Project overview

    st.subheader("Project Overview")

    st.write(
        """
        TalentHub AI is an academic prototype designed to
        compare candidate resumes with job descriptions.

        The system uses Natural Language Processing techniques
        to calculate text similarity and identify skills that
        are present or not detected.

        It demonstrates how text-based analysis can support
        an initial review of candidate qualifications.
        """
    )

    st.divider()

    # Problem statement

    st.subheader("Problem Statement")

    st.write(
        """
        Reviewing resumes manually can take considerable time.
        It may also be difficult to compare candidate
        qualifications consistently against job requirements.

        TalentHub AI demonstrates a text-based approach to
        support resume screening and skills comparison.
        """
    )

    st.divider()

    # Objectives

    st.subheader("Project Objectives")

    objectives = [

        "Extract text from PDF, DOCX and TXT resumes.",

        "Compare resume content with job descriptions.",

        "Calculate text similarity using TF-IDF and cosine similarity.",

        "Identify matched and missing skills.",

        "Present analysis results using a professional dashboard.",

        "Generate downloadable candidate analysis reports."

    ]

    for objective in objectives:

        st.markdown(f"- {objective}")

    st.divider()

    # Methodology

    st.subheader("Project Methodology")

    st.code(
        "Candidate Resume + Job Description\n"
        "              ↓\n"
        "         Text Extraction\n"
        "              ↓\n"
        "      Text Preprocessing\n"
        "              ↓\n"
        "       TF-IDF Vectorization\n"
        "              ↓\n"
        "      Cosine Similarity\n"
        "              ↓\n"
        "      Skills Identification\n"
        "              ↓\n"
        "   Matching Score + Skills Gap Analysis\n"
        "              ↓\n"
        "        Final Results",
        language="text"
    )

    st.divider()

    # Technologies

    st.subheader("Technologies Used")

    technologies = pd.DataFrame({

        "Technology": [

            "Python",

            "Streamlit",

            "Scikit-learn",

            "TF-IDF",

            "Cosine Similarity",

            "PyPDF2",

            "python-docx",

            "Pandas"

        ],

        "Purpose": [

            "Main programming language",

            "Web application interface",

            "Machine learning and text processing",

            "Text feature extraction",

            "Text similarity calculation",

            "PDF text extraction",

            "Word document text extraction",

            "Data processing and reporting"

        ]

    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Limitations

    st.subheader("Project Limitations")

    limitations = [

        "The skills vocabulary is predefined.",

        "Scanned image-based PDFs are not processed with OCR.",

        "TF-IDF measures text similarity, not actual job performance.",

        "The system does not make automatic hiring decisions.",

        "Analysis history is stored only during the current session."

    ]

    for limitation in limitations:

        st.markdown(f"- {limitation}")

    st.divider()

    st.caption(
        "TalentHub AI | Academic Capstone Design Project"
    )


# ============================================================
# END OF TALENTHUB AI APPLICATION
# ============================================================
