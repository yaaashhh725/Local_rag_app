# app.py
import os
import streamlit as st
import fitz  # PyMuPDF
from PIL import Image, ImageDraw
import json
import time

# Import our refactored functions/classes
from ingest import ingest_pdf
from qa import QASystem
from config import SOURCE_DOCUMENTS_PATH, VECTOR_STORE_PATH

# Define temporary folders
TEMP_UPLOADS_DIR = "temp_uploads"
TEMP_VECTOR_STORE_DIR = "temp_vector_store"

# Ensure temporary directories exist
os.makedirs(TEMP_UPLOADS_DIR, exist_ok=True)


# Helper function to highlight evidence (no changes needed here)
def highlight_evidence(doc_path, page_num, bboxes_string):
    """Renders a page and draws highlight boxes on it."""
    doc = fitz.open(doc_path)
    page = doc.load_page(page_num - 1)
    bboxes = json.loads(bboxes_string)
    pix = page.get_pixmap(dpi=200)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    draw = ImageDraw.Draw(img)
    for bbox in bboxes:
        scaled_bbox = [
            bbox[0] * pix.width / page.rect.width,
            bbox[1] * pix.height / page.rect.height,
            bbox[2] * pix.width / page.rect.width,
            bbox[3] * pix.height / page.rect.height
        ]
        draw.rectangle(scaled_bbox, outline="red", width=2)
    doc.close()
    return img

# --- Streamlit UI ---

st.set_page_config(page_title="PDF Q&A with Highlighting", layout="wide")
st.title("📄 PDF Q&A with Evidence Highlighting")

# Initialize session state variables
if 'qa_system' not in st.session_state:
    st.session_state.qa_system = None
if 'processed_file' not in st.session_state:
    st.session_state.processed_file = None

# Sidebar for file upload
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

    if uploaded_file is not None:
        # Process the uploaded file only if it's a new file
        if uploaded_file.name != st.session_state.processed_file:
            with st.spinner(f"Processing {uploaded_file.name}..."):
                # Save the uploaded file to a temporary location
                temp_file_path = os.path.join(TEMP_UPLOADS_DIR, uploaded_file.name)
                with open(temp_file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Define a unique vector store path for this file
                file_specific_vector_store_path = os.path.join(TEMP_VECTOR_STORE_DIR, f"{uploaded_file.name}_{int(time.time())}")

                # Run the ingestion process
                ingest_pdf(temp_file_path, file_specific_vector_store_path)

                # Initialize the QA system for the newly ingested document
                st.session_state.qa_system = QASystem(vector_store_path=file_specific_vector_store_path)
                st.session_state.processed_file = uploaded_file.name
                st.session_state.temp_file_path = temp_file_path
            
            st.success(f"✅ Ready to answer questions about **{uploaded_file.name}**")

# Main page for Q&A
if st.session_state.qa_system is None:
    st.info("Please upload a PDF document in the sidebar to begin.")
else:
    st.header(f"Ask a Question about: *{st.session_state.processed_file}*")
    question = st.text_input("Enter your question:", "")

    if question:
        with st.spinner("Searching for answers..."):
            result = st.session_state.qa_system.answer_question(question)
            
            st.subheader("Answer")
            st.markdown(result["answer"])
            
            st.subheader("Sources")
            if not result["source_documents"]:
                st.warning("No relevant sources found.")
            else:
                for i, doc in enumerate(result["source_documents"]):
                    with st.expander(f"Source {i+1}: {doc.metadata['source']} (Page {doc.metadata['page']})"):
                        st.markdown(f"**Content:**\n> {doc.page_content[:500]}...")
                        
                        if 'bboxes' in doc.metadata:
                            try:
                                highlighted_img = highlight_evidence(
                                    st.session_state.temp_file_path,
                                    doc.metadata['page'],
                                    doc.metadata['bboxes']
                                )
                                st.image(highlighted_img, caption=f"Evidence from Page {doc.metadata['page']}")
                            except Exception as e:
                                st.error(f"Could not highlight evidence for this source: {e}")