
# Intelligent Document Question Answering System using RAG and LLMs

## Project Overview

The Intelligent Document Question Answering System is a Python-based application that allows users to upload PDF documents and ask questions based on their content.

The system uses Retrieval-Augmented Generation (RAG) architecture to retrieve relevant information from uploaded documents and generate context-aware answers using a locally running Large Language Model (LLM).

It combines document processing, semantic search, vector embeddings, and local LLM integration to provide an interactive document question-answering experience.

## Key Features

- Upload PDF documents through an interactive interface.
- Extract text from PDF documents.
- Split extracted text into smaller chunks.
- Generate semantic embeddings using Sentence Transformers.
- Store and search document embeddings using FAISS.
- Retrieve relevant document context based on user questions.
- Generate context-based answers using Ollama and Llama 3.2:1b.
- Run the Large Language Model locally.
- Interactive web interface using Streamlit.

## Technologies Used

**Programming Language**
- Python

**Generative AI and LLM**
- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- Ollama
- Llama 3.2:1b

**Libraries and Frameworks**
- Streamlit
- Sentence Transformers
- FAISS
- PyPDF

**Development Tools**
- Visual Studio Code
- Jupyter Notebook
- Git and GitHub

## System Architecture

1. **Document Upload:** User uploads a PDF document.
2. **Text Extraction:** Extracts text from the uploaded PDF.
3. **Text Chunking:** Divides extracted text into smaller chunks.
4. **Embedding Generation:** Converts text chunks into semantic embeddings using Sentence Transformers.
5. **Vector Storage:** Stores embeddings in the FAISS vector database.
6. **Similarity Search:** Retrieves relevant document chunks based on the user's question.
7. **Context Preparation:** Combines retrieved information into context.
8. **Answer Generation:** Sends the question and retrieved context to the local Llama model through Ollama.
9. **Output:** Displays the generated answer in the Streamlit interface.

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

### 1. Clone the Repository

```bash
git clone https://github.com/AnkitaBhosale-1484/Intelligent-Document-QA-System.git
```

### 2. Navigate to Project Directory

```bash
cd Intelligent-Document-QA-System
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## Ollama Installation and LLM Setup

### 1. Download Ollama

Download and install Ollama for Windows:

https://ollama.com/download

### 2. Download Llama 3.2:1b Model

Open PowerShell or Command Prompt and execute:

```bash
ollama pull llama3.2:1b
```

### 3. Verify Ollama Installation

```bash
ollama --version
```

### 4. Verify Downloaded Model

```bash
ollama list
```

### 5. Run Llama Model

```bash
ollama run llama3.2:1b
```

Ollama provides a local environment to run the Llama language model for generating answers without requiring a cloud-based LLM API.

## Run the Application

After installing the dependencies and setting up Ollama, start the Streamlit application:

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## How to Use

1. Start the Ollama service.
2. Run the Streamlit application.
3. Upload a PDF document.
4. Wait for document processing and embedding generation.
5. Enter a question related to the uploaded document.
6. The system retrieves relevant document content using FAISS.
7. The local Llama model generates an answer using the retrieved context.
8. View the generated answer in the application.

## Advantages

- Uses Retrieval-Augmented Generation for document-based question answering.
- Provides semantic search instead of simple keyword matching.
- Uses a locally running LLM through Ollama.
- Reduces dependency on external cloud-based AI APIs.
- Makes information retrieval from PDF documents easier.

## Future Enhancements

- Support for multiple document formats.
- Multiple PDF document processing.
- Chat history management.
- Improved response generation.
- Source references for generated answers.

## Author

**Ankita Jagannath Bhosale**

GitHub: [AnkitaBhosale-1484](https://github.com/AnkitaBhosale-1484)

**Project:** Intelligent Document Question Answering System using RAG and Large Language Models.
