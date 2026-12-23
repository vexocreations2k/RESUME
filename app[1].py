import re

import pdfplumber
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Unga branch ku etha maari indha list ah maathunga
SKILLS = [
    "python", "java", "c++", "javascript", "typescript", "html", "css",
    "react", "node.js", "django", "flask", "spring boot", "sql", "mysql",
    "mongodb", "git", "github", "docker", "kubernetes", "aws", "azure",
    "linux", "machine learning", "deep learning", "data analysis",
    "pandas", "numpy", "tensorflow", "power bi", "excel", "rest api",
    "data structures", "algorithms", "oop", "communication", "teamwork",
    "problem solving",
]


def read_pdf(file):
    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def find_skills(text):
    text = " ".join(text.lower().split())
    found = set()
    for skill in SKILLS:
        # "java" nu thedumbodhu "javascript" match aaga koodadhu
        pattern = r"(?<![\w+#])" + re.escape(skill) + r"(?![\w+#])"
        if re.search(pattern, text):
            found.add(skill)
    return found


def text_similarity(resume, jd):
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform([resume, jd])
    except ValueError:  # useful words edhuvum illa na
        return 0.0
    return cosine_similarity(matrix[0], matrix[1])[0][0] * 100


st.title("Resume Analyzer")
resume_file = st.file_uploader("Resume upload pannunga (PDF)", type="pdf")
jd = st.text_area("Job description paste pannunga", height=200)

if st.button("Analyze"):
    if not resume_file or not jd.strip():
        st.warning("Resume and job description rendum venum.")
        st.stop()

    resume = read_pdf(resume_file)
    if not resume.strip():
        st.error("PDF la text illa. Scanned image PDF work aagadhu.")
        st.stop()

    needed = find_skills(jd)
    have = find_skills(resume)
    matched = needed & have
    missing = needed - have
    similarity = text_similarity(resume, jd)

    # Score = 70% skill match + 30% text similarity
    if needed:
        score = 0.7 * (len(matched) / len(needed) * 100) + 0.3 * similarity
    else:
        score = similarity
        st.info("JD la list la irukkura skills edhuvum illa; text similarity mattum.")

    st.metric("Match score", f"{score:.0f}%")
    st.progress(min(int(score), 100))
    st.subheader("Irukkura skills")
    st.write(", ".join(sorted(matched)) or "Edhuvum illa")
    st.subheader("Missing skills")
    st.write(", ".join(sorted(missing)) or "Edhuvum illa")

    st.subheader("Suggestions")
    for skill in sorted(missing):
        st.write(f"- {skill}: therinja resume la add pannunga, illa na kathukonga.")
    if not re.search(r"\bprojects?\b", resume, re.I):
        st.write("- Projects section add pannunga.")
    if not re.search(r"\d+\s*%", resume):
        st.write("- Achievements ah numbers oda ezhudhunga.")
