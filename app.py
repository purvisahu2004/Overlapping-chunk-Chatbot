import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Streamlit UI ---
st.set_page_config(page_title="Overlapping Chunking Q&A Chatbot", page_icon="🤖")
st.title("📘 Overlapping Chunking Q&A Chatbot")

uploaded_file = st.file_uploader("📂 Upload a PDF file", type=["pdf"])

# --- Helper function to extract text from PDF ---
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# --- Overlapping Chunking ---
def overlapping_chunking(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
        if end >= len(text):
            break
    return chunks

# --- Q&A Logic ---
def answer_question(chunks, question):
    vectorizer = TfidfVectorizer().fit(chunks + [question])
    vectors = vectorizer.transform(chunks + [question])
    
    similarity = cosine_similarity(vectors[-1], vectors[:-1]).flatten()
    best_chunk_index = similarity.argmax()
    best_chunk = chunks[best_chunk_index]
    return best_chunk  # returning the most relevant chunk as the "answer"

if uploaded_file:
    text = extract_text_from_pdf(uploaded_file)
    chunks = overlapping_chunking(text)

    st.success("✅ File processed successfully! Ask your question below 👇")
    question = st.text_input("💬 Enter your question:")

    if question:
        answer = answer_question(chunks, question)
        st.write("### 🧠 Answer:")
        st.write(answer)
