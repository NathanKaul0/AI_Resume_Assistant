import streamlit as st
import PyPDF2
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
#from sentence_transformers import SentenceTransformer, util
import tempfile
import openai
from openai import OpenAI
import os

# Helper functions
def extract_text_from_pdf(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    text = " ".join([page.extract_text() for page in reader.pages if page.extract_text()])
    return re.sub(r'\W+', ' ', text.lower())

def get_similarity_tfidf(resume_text, job_text):
    vectorizer = TfidfVectorizer(stop_words='english')
    matrix = vectorizer.fit_transform([resume_text, job_text])
    score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    return score, vectorizer, matrix

def get_top_missing_keywords(vectorizer, matrix, resume_text, job_text, top_n=10):
    job_vector = matrix.toarray()[1]
    feature_names = vectorizer.get_feature_names_out()
    resume_words = set(resume_text.split())
    job_words = set(job_text.split())
    missing = job_words - resume_words
    keyword_scores = {
        word: job_vector[i] for i, word in enumerate(feature_names) if word in missing
    }
    return sorted(keyword_scores.items(), key=lambda x: -x[1])[:top_n]

def generate_wordcloud(text, title):
    wc = WordCloud(width=800, height=400, background_color='white').generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(title)
    ax.axis('off')
    st.pyplot(fig)

def suggest_changes_openai(job_text, keywords, bullets):
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    prompt = f"""You are an expert resume assistant. Slightly tweak or replace the following resume bullet points to incorporate the important keywords from the job description. Do not fabricate experience. Ignore keywords that don't fit.

    Job Posting: {job_text[:1000]}...
    Keywords: {', '.join(keywords)}
    Resume Bullets: {bullets}
    """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a helpful assistant that improves resumes."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content

def show_heatmap(matrix, vectorizer):
    feature_names = vectorizer.get_feature_names_out()
    df = pd.DataFrame(matrix.toarray(), index=["Resume", "Job"], columns=feature_names)

    # Focus on the most relevant keywords in the job description
    top_features = df.loc["Job"].sort_values(ascending=False).head(20)
    df_top = df[top_features.index]

    plt.figure(figsize=(12, 6))
    sns.heatmap(df_top.T, annot=True, cmap="YlGnBu")
    plt.title("Top 20 TF-IDF Keywords: Resume vs. Job")
    st.pyplot(plt.gcf())


# Streamlit UI
st.title("📄 Resume vs Job Description Screener")

resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
job_file = st.file_uploader("Upload Job Description (PDF)", type=["pdf"])

if resume_file and job_file:
    resume_text = extract_text_from_pdf(resume_file)
    job_text = extract_text_from_pdf(job_file)

    score, vectorizer, matrix = get_similarity_tfidf(resume_text, job_text)
    top_keywords = get_top_missing_keywords(vectorizer, matrix, resume_text, job_text)

    st.metric("Similarity Score", f"{score:.2f}")
    st.subheader("Top Missing Keywords")
    st.table(pd.DataFrame(top_keywords, columns=["Keyword", "Importance Score"]))

    st.subheader("Word Clouds")
    col1, col2 = st.columns(2)
    with col1:
        generate_wordcloud(resume_text, "Resume")
    with col2:
        generate_wordcloud(job_text, "Job Description")
    with st.expander("📊 TF-IDF Heatmap"):
        show_heatmap(matrix, vectorizer)

    with st.expander("💡 GPT-Powered Resume Suggestions"):
        bullets = resume_text.split(". ")[:5]  # Example bullets, customize per actual structure
        suggestions = suggest_changes_openai(job_text, [kw for kw, _ in top_keywords], bullets)
        st.markdown(suggestions)

else:
    st.info("Please upload both your resume and a job description PDF to begin.")
