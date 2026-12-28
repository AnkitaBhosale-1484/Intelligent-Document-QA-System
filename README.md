
# Intelligent Document Question Answering System

## Project Overview
An Intelligent Document Question Answering System that allows users to upload PDF documents and ask questions based on their content.

The system uses Retrieval-Augmented Generation (RAG) and Large Language Models (LLMs) to retrieve relevant information and generate context-based answers.

## Key Features
- Upload PDF documents.
- Extract text from PDF files.
- Generate semantic embeddings.
- Retrieve relevant document context.
- Ask questions based on uploaded documents.
- Generate answers using a local Large Language Model.
- Interactive web interface using Streamlit.

## Technologies Used
- Python
- Streamlit
- Retrieval-Augmented Generation (RAG)
- FAISS
- Sentence Transformers
- Large Language Models (LLMs)

## Project Structure
```text
Intelligent_Document_QA_System/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── venv/
```

## Installation and Setup

### 1. Clone Repository
```bash
git clone https://github.com/AnkitaBhosale-1484/Intelligent-Document-QA-System.git
```

### 2. Navigate to Project
```bash
cd Intelligent-Document-QA-System
```

### 3. Create Virtual Environment
```bash
python -m venv venv
```

### 4. Activate Environment (Windows)
```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies
```bash
pip install -r requirements.txt
```

### 6. Run Application
```bash
streamlit run app.py
```

## Author
**Ankita Jagannath Bhosale**

GitHub: [AnkitaBhosale-1484](https://github.com/AnkitaBhosale-1484)
