
# ============================================================
#                 Ankita Bhosale
# Project Name : Intelligent Document Question Answering System
#                using RAG and Large Language Models
#
# Author       : Ankita Bhosale
# Date         : 15/11/2026
#
# Description  :
# PDF Question Answering System using RAG, FAISS,
# Sentence Transformers, Groq API and Ollama.
# Groq works directly without local Ollama installation.
# ============================================================

import streamlit as st
import PyPDF2
import faiss
import numpy as np
import requests
import os
import re

from sentence_transformers import SentenceTransformer


# ============================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Ankita Bhosale | Intelligent Document QA System",
    page_icon="📄",
    layout="wide"
)


# ============================================================
# FUNCTION 1: EXTRACT TEXT FROM PDF
# ============================================================

def extract_text_from_pdf(pdf_file):

    text = ""

    try:

        pdf_reader = PyPDF2.PdfReader(pdf_file)

        for page_number, page in enumerate(pdf_reader.pages):

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    except Exception as e:

        st.error(f"Error while reading PDF: {e}")

    return text


# ============================================================
# FUNCTION 2: SPLIT TEXT INTO CHUNKS
# ============================================================

def split_text_into_chunks(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start = end - overlap

    return chunks


# ============================================================
# FUNCTION 3: LOAD EMBEDDING MODEL
# ============================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


# ============================================================
# FUNCTION 4: CREATE FAISS VECTOR DATABASE
# ============================================================

def create_vector_database(chunks, embedding_model):

    embeddings = embedding_model.encode(chunks)

    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index, embeddings


# ============================================================
# FUNCTION 5: SEARCH RELEVANT CHUNKS
# ============================================================

def search_relevant_chunks(
    question,
    chunks,
    index,
    embedding_model,
    top_k=3
):

    question_embedding = embedding_model.encode([question])

    question_embedding = np.array(
        question_embedding
    ).astype("float32")

    number_of_results = min(top_k, len(chunks))

    distances, indices = index.search(
        question_embedding,
        number_of_results
    )

    relevant_chunks = []

    for i in indices[0]:

        if 0 <= i < len(chunks):

            relevant_chunks.append(chunks[i])

    return relevant_chunks


# ============================================================
# FUNCTION 6: CHECK DEFINITION IN CONTEXT
# ============================================================

def check_definition_in_context(question, context):

    question_lower = question.lower().strip()

    patterns = [
        r"what is\s+(.+?)\??$",
        r"define\s+(.+?)\??$",
        r"meaning of\s+(.+?)\??$"
    ]

    for pattern in patterns:

        match = re.match(pattern, question_lower)

        if match:

            subject = match.group(1).strip()

            subject = re.sub(
                r"^(a|an|the)\s+",
                "",
                subject
            )

            subject = subject.rstrip("?.")

            if not subject:
                return True

            definition_patterns = [

                rf"\b{re.escape(subject)}\b\s+"
                rf"(is|means|refers to|stands for)\b",

                rf"\b{re.escape(subject)}\b\s*[:\-]\s*"
                rf"(a|an|the)\b"

            ]

            for definition_pattern in definition_patterns:

                if re.search(
                    definition_pattern,
                    context,
                    re.IGNORECASE
                ):

                    return True

            return False

    return True


# ============================================================
# FUNCTION 7: OLLAMA LOCAL LLM
# Original function preserved.
# Ollama is optional.
# ============================================================

def ask_llm(question, context):

    prompt = f"""
You are an intelligent document question answering assistant
created by Ankita Bhosale.

Project:
Intelligent Document Question Answering System using RAG
and Large Language Models.

Instructions:
1. Answer only from the given context.
2. Do not use outside knowledge.
3. If the answer is not present in the context, say:
   "I could not find the answer in the uploaded PDF."
4. Give clear and simple explanation.
5. If required, answer in bullet points.

Context:
{context}

Question:
{question}

Answer:
"""

    url = "http://localhost:11434/api/generate"

    payload = {

        "model": "llama3.2:1b",

        "prompt": prompt,

        "stream": False

    }

    try:

        response = requests.post(
            url,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        return result["response"]

    except requests.exceptions.ConnectionError:

        return (
            "Ollama is not running. "
            "Please start Ollama and run: "
            "ollama run llama3.2:1b"
        )

    except requests.exceptions.Timeout:

        return "The request to Ollama timed out. Please try again."

    except Exception as e:

        return f"Error while communicating with Ollama: {e}"


# ============================================================
# FUNCTION 8: GROQ CLOUD API
# Generates answers directly using Groq API.
# Ollama installation is NOT required.
# ============================================================

def ask_groq(question, context):

    prompt = f"""
You are an intelligent document question answering assistant
created by Ankita Bhosale.

Project:
Intelligent Document Question Answering System using RAG
and Large Language Models.

Instructions:

1. Answer only from the given PDF context.
2. Do not use outside knowledge.
3. If the answer is not present in the context, say:
   "I could not find the answer in the uploaded PDF."
4. Give clear and simple explanations.
5. Use bullet points wherever necessary.
6. Answer according to the user's question.

Context:
{context}

Question:
{question}

Answer:
"""

    # --------------------------------------------------------
    # READ GROQ API KEY
    # --------------------------------------------------------

    try:

        api_key = st.secrets.get("GROQ_API_KEY", "")

    except Exception:

        api_key = ""

    if not api_key:

        api_key = os.environ.get("GROQ_API_KEY", "")

    if not api_key:

        return (
            "Groq API Key not found. "
            "Please configure GROQ_API_KEY in secrets.toml."
        )

    # --------------------------------------------------------
    # GROQ API ENDPOINT
    # --------------------------------------------------------

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {

        "Authorization": f"Bearer {api_key}",

        "Content-Type": "application/json"

    }

    # --------------------------------------------------------
    # GROQ MODEL PAYLOAD
    # --------------------------------------------------------

    payload = {

        "model": "openai/gpt-oss-120b",

        "messages": [

            {
                "role": "system",
                "content": (
                    "You are a document question answering assistant. "
                    "Answer using only the supplied PDF context. "
                    "Do not invent information."
                )
            },

            {
                "role": "user",
                "content": prompt
            }

        ],

        "max_completion_tokens": 1500

    }

    # --------------------------------------------------------
    # SEND REQUEST TO GROQ API
    # --------------------------------------------------------

    try:

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        answer = result["choices"][0]["message"]["content"]

        if not answer:

            return "Groq returned an empty answer. Please try again."

        return answer.strip()

    # --------------------------------------------------------
    # ERROR HANDLING
    # --------------------------------------------------------

    except requests.exceptions.HTTPError:

        try:

            error_details = response.json()

            error_message = error_details.get(
                "error", {}
            ).get(
                "message",
                response.text
            )

            return f"Groq API Error: {error_message}"

        except Exception:

            return f"Groq API HTTP Error: {response.status_code}"

    except requests.exceptions.ConnectionError:

        return (
            "Unable to connect to Groq API. "
            "Please check your internet connection."
        )

    except requests.exceptions.Timeout:

        return "Groq API request timed out. Please try again."

    except Exception as e:

        return f"Error while communicating with Groq API: {e}"


# ============================================================
# FUNCTION 9: PROJECT FLOW
# ============================================================

def show_project_flow():

    st.markdown("""
### Complete Project Flow

```text
PDF Upload
    |
    v
Extract Text from PDF
    |
    v
Split Text into Chunks
    |
    v
Convert Chunks into Embeddings
    |
    v
Store Embeddings in FAISS Vector Database
    |
    v
User Asks Question
    |
    v
Convert Question into Embedding
    |
    v
Search Similar Chunks
    |
    v
Prepare Context
    |
    v
Send Context + Question to LLM
    |
    v
Groq Cloud API / Ollama Local
    |
    v
Generate Final Answer
```
""")


# ============================================================
# CUSTOM BRANDING CSS
# ============================================================

st.markdown("""
<style>

/* Main Background */

.stApp {
    background: linear-gradient(to right, #0f172a, #1e293b);
    color: white;
}

/* Main Title */

.main-title {
    font-size: 42px;
    font-weight: bold;
    color: #38bdf8;
    text-align: center;
    text-shadow: 2px 2px 5px black;
    margin-top: 10px;
}

/* Project Subtitle */

.sub-title {
    font-size: 24px;
    font-weight: bold;
    color: #facc15;
    text-align: center;
    margin-bottom: 20px;
}

/* Branding Information Box */

.brand-box {
    background: linear-gradient(to right, #1e3a8a, #2563eb);
    color: white;
    border-left: 8px solid #facc15;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 20px;
    box-shadow: 0px 0px 15px rgba(0,0,0,0.4);
    font-size: 17px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #111827;
    color: white;
}

/* Headers */

h1, h2, h3 {
    color: #38bdf8 !important;
}

/* Buttons */

.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: #facc15;
}

/* Text Input */

.stTextInput input {
    background-color: #f8fafc;
    color: black;
}

/* Text Area */

.stTextArea textarea {
    background-color: #f8fafc;
    color: black;
}

/* Success Message */

.stSuccess {
    background-color: #14532d;
    color: white;
}

/* Metric Labels */

[data-testid="stMetricLabel"] {
    color: #f8fafc !important;
    font-size: 16px !important;
    font-weight: bold !important;
}

/* Metric Values */

[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-size: 28px !important;
    font-weight: bold !important;
}

/* File Uploader Label */

[data-testid="stFileUploader"] label {
    color: #f8fafc !important;
    font-weight: bold !important;
}

/* Text Input Label */

.stTextInput label {
    color: #f8fafc !important;
    font-size: 16px !important;
    font-weight: bold !important;
}

/* Text Area Label */

.stTextArea label {
    color: #f8fafc !important;
    font-weight: bold !important;
}

/* Subheaders */

.stApp h1,
.stApp h2,
.stApp h3 {
    color: #38bdf8 !important;
}

/* Normal Text */

.stApp p,
.stApp label,
.stApp .stMarkdown {
    color: #f8fafc;
}

/* Input Text */

.stTextInput input,
.stTextArea textarea {
    background-color: #f8fafc !important;
    color: #111827 !important;
}

/* Footer */

.footer {
    text-align: center;
    color: #cbd5e1;
    font-size: 15px;
    margin-top: 40px;
}

/* Hide Toolbar */

[data-testid="stToolbar"] {
    visibility: hidden;
}

#MainMenu, footer, header {
    visibility: hidden;
}

/* Generated Answer Visibility */

div[data-testid="stAlert"] p {
    color: #14532d !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    line-height: 1.7 !important;
}

div[data-testid="stAlert"] {
    background-color: #dcfce7 !important;
    border-radius: 10px !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER SECTION
# ============================================================

st.markdown(
    '<div class="main-title">Ankita Bhosale</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Intelligent Document Question Answering System '
    'using RAG and Large Language Models'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="brand-box">

<b>Author:</b> Ankita Bhosale<br><br>

<b>Date:</b> 15/11/2026<br><br>

<b>Technology:</b><br>

Python, Streamlit, PyPDF2, Sentence Transformers,
FAISS, Ollama, Llama3, Groq API<br><br>

<b>Tagline:</b><br>

Intelligent Document Question Answering System

</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR SECTION
# ============================================================

with st.sidebar:

    st.header("📘 Project Information")

    st.write("""
    This project demonstrates a complete RAG-based
    PDF Question Answering System.
    """)

    # GROQ IS DEFAULT PROVIDER

    st.subheader("🤖 Select LLM Provider")

    llm_provider = st.selectbox(
        "Choose Answer Generation Model",
        [
            "Groq API (Cloud)",
            "Ollama (Local)"
        ],
        index=0
    )

    if llm_provider == "Groq API (Cloud)":

        st.success(
            "Using Groq Cloud API. "
            "Ollama installation is not required."
        )

    else:

        st.info(
            "Using local Ollama Llama 3.2:1b model."
        )

    st.divider()

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - PyPDF2
    - Sentence Transformers
    - FAISS
    - Ollama
    - Llama3
    - Groq API
    """)

    st.subheader("Concepts Covered")

    st.markdown("""
    - PDF Processing
    - Text Chunking
    - Embeddings
    - Vector Database
    - Semantic Search
    - RAG
    - LLM
    - Prompt Engineering
    """)

    st.subheader("LLM Information")

    if llm_provider == "Groq API (Cloud)":

        st.write("Model: GPT-OSS 120B")

        st.write("Provider: Groq Cloud")

    else:

        st.write("Model: Llama 3.2:1b")

        st.write("Provider: Ollama Local")

        st.code("ollama run llama3.2:1b")


# ============================================================
# MAIN APPLICATION
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "Upload PDF",
    "Project Flow",
    "Technical Concepts"
])


# ============================================================
# TAB 1: UPLOAD PDF AND QUESTION ANSWERING
# ============================================================

with tab1:

    st.header("Upload PDF Document")

    uploaded_file = st.file_uploader(
        "Upload your PDF file here",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.success("PDF uploaded successfully!")

        with st.spinner("Loading embedding model..."):

            embedding_model = load_embedding_model()

        with st.spinner("Extracting text from PDF..."):

            pdf_text = extract_text_from_pdf(uploaded_file)

        if not pdf_text.strip():

            st.error(
                "No readable text found in the uploaded PDF."
            )

        else:

            st.subheader("Extracted Text Preview")

            st.text_area(
                "First 2000 characters from PDF",
                pdf_text[:2000],
                height=220
            )

            with st.spinner("Splitting text into chunks..."):

                chunks = split_text_into_chunks(pdf_text)

            if not chunks:

                st.error("No valid text chunks were created.")

            else:

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Total Characters",
                        len(pdf_text)
                    )

                with col2:

                    st.metric(
                        "Total Chunks",
                        len(chunks)
                    )

                with col3:

                    st.metric(
                        "Chunk Size",
                        "500 chars"
                    )

                with st.spinner(
                    "Creating embeddings and FAISS vector database..."
                ):

                    index, embeddings = create_vector_database(
                        chunks,
                        embedding_model
                    )

                st.success(
                    "Vector database created successfully!"
                )

                st.subheader("Ask Question from Uploaded PDF")

                question = st.text_input(
                    "Enter your question",
                    placeholder="Type your question about the uploaded PDF..."
                )

                if question.strip():

                    with st.spinner(
                        "Searching relevant content from PDF..."
                    ):

                        relevant_chunks = search_relevant_chunks(
                            question,
                            chunks,
                            index,
                            embedding_model,
                            top_k=3
                        )

                    context = "\n\n".join(relevant_chunks)

                    st.subheader("Retrieved Relevant Context")

                    with st.expander(
                        "Click here to view retrieved context"
                    ):

                        st.write(context)

                    # ============================================
                    # SELECTED LLM PROVIDER
                    # ============================================

                    if llm_provider == "Groq API (Cloud)":

                        with st.spinner(
                            "Generating answer using Groq Cloud API..."
                        ):

                            answer = ask_groq(
                                question,
                                context
                            )

                    else:

                        with st.spinner(
                            "Generating answer using local Ollama LLM..."
                        ):

                            answer = ask_llm(
                                question,
                                context
                            )

                    # ============================================
                    # DISPLAY GENERATED ANSWER
                    # ============================================

                    st.subheader("Generated Answer")

                    st.success(answer)


# ============================================================
# TAB 2: PROJECT FLOW
# ============================================================

with tab2:

    st.header("RAG Architecture Flow")

    show_project_flow()


# ============================================================
# TAB 3: TECHNICAL CONCEPTS
# ============================================================

with tab3:

    st.header("Technical Concepts Used")

    st.markdown("""

### 1. PDF Processing

PyPDF2 is used to extract text from PDF pages.

### 2. Text Chunking

Large PDF text is divided into smaller overlapping chunks.

### 3. Embeddings

Sentence Transformers convert text chunks into numerical vectors.

### 4. Vector Database

FAISS stores embeddings and performs fast similarity search.

### 5. Semantic Search

User question is converted into embedding and matched with PDF chunks.

### 6. RAG

Retrieval Augmented Generation retrieves relevant context
before generating the answer.

### 7. LLM

The system supports Groq Cloud GPT-OSS 120B
and local Ollama Llama 3.2:1b.

### 8. Prompt Engineering

Context and question are combined into a structured prompt.

### 9. Multiple LLM Providers

The system supports cloud-based answer generation
using Groq API and local answer generation using Ollama.

""")


# ============================================================
# FOOTER SECTION
# ============================================================

st.markdown(
"""
<div style="
    text-align: center;
    padding: 25px;
    margin-top: 30px;
    background: linear-gradient(to right, #1e3a8a, #2563eb);
    border-top: 3px solid #38bdf8;
    border-radius: 12px;
    color: white;
">

<h3 style="color: #38bdf8;">Ankita Bhosale</h3>

<p style="color: white;">
Intelligent Document Question Answering System
</p>

<p style="color: #cbd5e1;">
Project developed by Ankita Bhosale | Date: 15/11/2026
</p>

</div>
""",
unsafe_allow_html=True
)
