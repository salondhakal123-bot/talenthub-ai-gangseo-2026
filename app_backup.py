import streamlit as st

st.set_page_config(
    page_title="AI Resume and Job Matching System",
    page_icon="📄",
    layout="wide"
)

st.title("AI Resume and Job Matching System")

st.write("Upload your resume and compare it with a job description.")

st.header("1. Upload Your Resume")

resume = st.file_uploader(
    "Choose your resume",
    type=["pdf", "docx", "txt"]
)

st.header("2. Enter Job Description")

job_description = st.text_area(
    "Paste the job requirements here",
    height=200
)

if st.button("Analyze Resume and Match Job"):

    if resume is None:
        st.error("Please upload your resume.")

    elif not job_description.strip():
        st.error("Please enter a job description.")

    else:
        st.success("Your resume and job description are ready for analysis!")