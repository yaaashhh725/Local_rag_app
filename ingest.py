import os
import shutil
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from tqdm import tqdm
import json

from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from config import (
    SOURCE_DOCUMENTS_PATH,
    VECTOR_STORE_PATH,
    EMBEDDING_MODEL_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

def extract_text_and_coords_from_page(page):
    """Extracts text and bounding box coordinates from a native PDF page."""
    text_blocks = page.get_text("blocks")
    extracted_data = []
    for block in text_blocks:
        x0, y0, x1, y1, text, _, _ = block
        if text.strip():
            # Clean up text by removing excessive newlines and spaces
            clean_text = ' '.join(text.split())
            extracted_data.append({
                "text": clean_text,
                "bbox": (x0, y0, x1, y1)
            })
    return extracted_data

def ocr_page(page):
    """Performs OCR on a page image if it's scanned."""
    pix = page.get_pixmap(dpi=300)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    text = pytesseract.image_to_string(img)
    clean_text = ' '.join(text.split())
    # For OCR'd text, we use the full page as the bounding box
    page_bbox = (0, 0, page.rect.width, page.rect.height)
    return [{"text": clean_text, "bbox": page_bbox}] if clean_text else []


def process_pdf(file_path):
    """
    Processes a single PDF, applying a hybrid extraction strategy.
    Returns a list of LangChain Document objects for the entire PDF.
    """
    doc_mu = fitz.open(file_path)
    all_page_data = []
    
    print(f"Processing {os.path.basename(file_path)}...")

    for page_num, page in enumerate(tqdm(doc_mu, desc="Extracting pages")):
        # Try native text extraction first
        page_content = extract_text_and_coords_from_page(page)

        # If native extraction yields little text, fallback to OCR
        if not page_content or sum(len(d['text']) for d in page_content) < 100:
             page_content = ocr_page(page)

        # Create a single LangChain Document for the page
        page_text = "\n".join([item['text'] for item in page_content])
        bboxes = [item['bbox'] for item in page_content]
        bboxes_json_string = json.dumps(bboxes)
        # We store the bounding boxes of the text blocks in the metadata
        page_document = Document(
            page_content=page_text,
            metadata={
                "source": os.path.basename(file_path),
                "page": page_num + 1,
                "bboxes": bboxes_json_string
            }
        )
        all_page_data.append(page_document)

    return all_page_data


def ingest_pdf(file_path: str, vector_store_path: str):
    """
    Ingests a single PDF file and stores its vectors in the specified ChromaDB path.
    """
    if os.path.exists(vector_store_path):
        print(f"Vector store at {vector_store_path} exists. Deleting and rebuilding.")
        shutil.rmtree(vector_store_path)

    # Process the single PDF
    docs_for_chunking = process_pdf(file_path)

    # Chunk the documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunked_docs = text_splitter.split_documents(docs_for_chunking)

    print(f"Created {len(chunked_docs)} chunks from {os.path.basename(file_path)}.")
    
    # Create embeddings
    print("Creating embeddings and building vector store...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    
    # Create Chroma vector store
    vector_store = Chroma.from_documents(
        documents=chunked_docs,
        embedding=embeddings,
        persist_directory=vector_store_path
    )
    
    print("Ingestion complete!")
    print(f"Vector store created at: {vector_store_path}")


def main():
    """Main function to run the ingestion pipeline."""
    if os.path.exists(VECTOR_STORE_PATH):
        print(f"Vector store already exists at {VECTOR_STORE_PATH}. Deleting and rebuilding.")
        shutil.rmtree(VECTOR_STORE_PATH)

    # Load all documents from the source directory
    all_docs_for_chunking = []
    pdf_files = [f for f in os.listdir(SOURCE_DOCUMENTS_PATH) if f.lower().endswith(".pdf")]
    
    for pdf_file in pdf_files:
        file_path = os.path.join(SOURCE_DOCUMENTS_PATH, pdf_file)
        all_docs_for_chunking.extend(process_pdf(file_path))

    # Chunk the documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunked_docs = text_splitter.split_documents(all_docs_for_chunking)

    print(f"Created {len(chunked_docs)} chunks from {len(pdf_files)} documents.")
    
    # Create embeddings
    print("Creating embeddings and building vector store...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    
    # Create Chroma vector store
    vector_store = Chroma.from_documents(
        documents=chunked_docs,
        embedding=embeddings,
        persist_directory=VECTOR_STORE_PATH
    )
    
    print("Ingestion complete!")
    print(f"Vector store created at: {VECTOR_STORE_PATH}")


if __name__ == "__main__":
    main()