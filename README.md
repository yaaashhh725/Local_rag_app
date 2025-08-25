# PDF Q&A with Evidence Highlighting Completely Locally

This project is a Streamlit-based application for question answering over PDF documents. It uses LangChain, HuggingFace embeddings, and Ollama LLMs to retrieve relevant information from uploaded PDFs and highlights the evidence directly on the document pages.

## Features
- Upload PDF documents
- Hybrid text extraction (native and OCR)
- Chunking and vector storage with ChromaDB
- Question answering using LLMs
- Source highlighting with bounding boxes

## Setup
1. Clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Install and run Ollama for LLM support: [Ollama Installation Guide](https://ollama.com/download)
4. Start the app:
   ```bash
   streamlit run app.py
   ```

## Usage
- Upload a PDF using the sidebar.
- Ask questions about the document.
- View answers and highlighted sources.

## Screenshot
[![App Screenshot](image/image.png)](image/image.png~)
<!-- Replace LINK_TO_SCREENSHOT with your actual screenshot URL -->

## File Structure
- `app.py` - Streamlit UI and main app logic
- `ingest.py` - PDF ingestion and vector store creation
- `qa.py` - Question answering system
- `config.py` - Configuration settings
- `requirements.txt` - Python dependencies
- `documents/` - Folder for source PDFs
- `vector_store/` - Persistent vector store
- `temp_uploads/` and `temp_vector_store/` - Temporary files and stores

## License
MIT
