# Intelligent Document Question Answering System using RAG and LLMs

## Project Overview

The Intelligent Document Question Answering System is a Python-based application that allows users to upload PDF documents and ask questions based on their content.

The system uses **Retrieval-Augmented Generation (RAG)** architecture to retrieve relevant information from uploaded documents and generate context-aware answers using Large Language Models (LLMs).

It combines document processing, semantic search, vector embeddings, and LLM integration to provide an interactive document question-answering experience.

The application supports two LLM providers:

- **Ollama:** Runs a local LLM using Llama 3.2:1b.
- **Groq API:** Uses a cloud-based LLM to generate answers, making cloud deployment possible without installing Ollama on the hosting server.

## Key Features

- Upload PDF documents through an interactive interface.
- Extract text from PDF documents.
- Split extracted text into smaller chunks.
- Generate semantic embeddings using Sentence Transformers.
- Store and search document embeddings using FAISS.
- Retrieve relevant document context based on user questions.
- Generate context-based answers using Ollama or Groq API.
- Support for local LLM execution through Ollama.
- Support for cloud-based answer generation through Groq API.
- Interactive web interface using Streamlit.
- Answers are generated using the retrieved PDF context.

## Technologies Used

### Programming Language
- Python

### Generative AI and LLM
- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- Ollama
- Llama 3.2:1b
- Groq API

### Libraries and Frameworks
- Streamlit
- PyPDF2
- Sentence Transformers
- FAISS
- NumPy
- Requests

### Development Tools
- Visual Studio Code
- Jupyter Notebook
- Git and GitHub

## System Architecture

1. **Document Upload:** User uploads a PDF document through the Streamlit interface.
2. **Text Extraction:** Extracts text from the uploaded PDF.
3. **Text Chunking:** Divides extracted text into smaller chunks.
4. **Embedding Generation:** Converts text chunks into semantic embeddings using Sentence Transformers.
5. **Vector Storage:** Stores embeddings in the FAISS vector database.
6. **Similarity Search:** Retrieves relevant document chunks based on the user's question.
7. **Context Preparation:** Combines retrieved information into context.
8. **Answer Generation:** Sends the question and retrieved context to the selected LLM provider (Ollama or Groq API).
9. **Output:** Displays the generated answer in the Streamlit interface.

## Project Structure

```text
Intelligent-Document-QA-System/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── .streamlit/
    └── secrets.toml
```

Note: The `secrets.toml` file is used for local API key configuration and should not be uploaded to GitHub. The virtual environment folder (`venv/`) is also excluded from the repository.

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

For Windows Command Prompt:

```cmd
venv\Scripts\activate.bat
```

### 5. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## LLM Provider Setup

The application supports both Ollama and Groq API for answer generation.

### Option 1: Ollama (Local LLM)

#### 1. Download Ollama

Download and install Ollama for Windows:

https://ollama.com/download

#### 2. Download Llama 3.2:1b Model

```bash
ollama pull llama3.2:1b
```

#### 3. Verify Ollama Installation

```bash
ollama --version
```

#### 4. Verify Downloaded Model

```bash
ollama list
```

#### 5. Run Llama Model

```bash
ollama run llama3.2:1b
```

Ollama provides a local environment to run the Llama language model without requiring a cloud-based LLM API.

### Option 2: Groq API (Cloud LLM)

Groq API allows the application to generate answers using a cloud-based LLM without installing or running Ollama on the hosting server.

#### 1. Create a Groq API Key

Visit:

https://console.groq.com/keys

Create an API key from your Groq account.

#### 2. Configure API Key Locally

Create a folder named `.streamlit` in the project directory.

Inside it, create a file named `secrets.toml`.

Add the following configuration:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Replace `your_groq_api_key` with your actual API key.

**Security Note:** Never upload your API key or `secrets.toml` file to GitHub.

## Run the Application

After installing the dependencies and configuring your preferred LLM provider, start the Streamlit application:

```bash
streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

## How to Use

1. Start the Streamlit application.
2. Select the preferred LLM provider (Ollama or Groq API).
3. Upload a PDF document.
4. Wait for document processing and embedding generation.
5. Enter a question related to the uploaded document.
6. The system retrieves relevant document content using FAISS.
7. The selected LLM generates an answer using the retrieved context.
8. View the generated answer in the application.

The system is designed to answer questions using the uploaded PDF context and avoid generating unsupported information.

## Cloud Deployment using Streamlit Community Cloud

The application can be deployed using Streamlit Community Cloud with Groq API as the cloud-based LLM provider.

### 1. Open Streamlit Community Cloud

https://share.streamlit.io/

### 2. Sign in with GitHub

Log in using your GitHub account.

### 3. Create a New App

Select the GitHub repository:

`AnkitaBhosale-1484/Intelligent-Document-QA-System`

Select:

- Branch: `main`
- Main file path: `app.py`

### 4. Configure Groq API Key

Open Advanced Settings and add the following under Secrets:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

### 5. Deploy

Click **Deploy** to launch the application.

Once deployment is successful, Streamlit Community Cloud provides a public application URL.

**Note:** For cloud deployment, select Groq API. The local Ollama server running on your computer is not automatically available on Streamlit Community Cloud.

## Advantages

- Uses Retrieval-Augmented Generation for document-based question answering.
- Provides semantic search instead of simple keyword matching.
- Supports both local and cloud-based LLM providers.
- Uses Ollama for local answer generation.
- Uses Groq API for cloud-based answer generation.
- Reduces the need to install a local LLM on the cloud hosting server.
- Makes information retrieval from PDF documents easier.
- Provides an interactive interface through Streamlit.

## Future Enhancements

- Support for multiple document formats.
- Multiple PDF document processing.
- Chat history management.
- Improved response generation.
- Source references for generated answers.
- Enhanced document retrieval accuracy.

## Author

**Ankita Jagannath Bhosale**

GitHub: https://github.com/AnkitaBhosale-1484

Project: Intelligent Document Question Answering System using RAG and LLMs
