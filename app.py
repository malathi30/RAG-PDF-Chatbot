import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_groq import ChatGroq
from langchain.chains.question_answering import load_qa_chain

# =========================
# LOAD ENV VARIABLES
# =========================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

# =========================
# PAGE SETTINGS
# =========================

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 RAG PDF Chatbot")
st.write("Upload a PDF and ask questions from it.")

# =========================
# FILE UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if uploaded_file is not None:

    # =========================
    # SAVE TEMP PDF
    # =========================

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.read())
        temp_pdf_path = temp_file.name

    st.success("PDF Uploaded Successfully!")

    # =========================
    # LOAD PDF
    # =========================

    loader = PyPDFLoader(temp_pdf_path)
    documents = loader.load()

    st.write(f"Pages Loaded: {len(documents)}")

    # =========================
    # SPLIT INTO CHUNKS
    # =========================

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = text_splitter.split_documents(documents)

    st.write(f"Chunks Created: {len(docs)}")

    # =========================
    # CREATE EMBEDDINGS
    # =========================

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # =========================
    # VECTOR DATABASE
    # =========================

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings
    )

    # =========================
    # RETRIEVER
    # =========================

    retriever = vectorstore.as_retriever()

    # =========================
    # USER QUESTION
    # =========================

    query = st.text_input("Ask a question from the PDF")

    if query:

        # =========================
        # RETRIEVE RELEVANT DOCS
        # =========================

        relevant_docs = retriever.get_relevant_documents(query)

        # =========================
        # LOAD GROQ MODEL
        # =========================

        llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="llama-3.1-8b-instant"
        )

        # =========================
        # QA CHAIN
        # =========================

        chain = load_qa_chain(
            llm,
            chain_type="stuff"
        )

        # =========================
        # GENERATE RESPONSE
        # =========================

        response = chain.run(
            input_documents=relevant_docs,
            question=query
        )

        # =========================
        # DISPLAY ANSWER
        # =========================

        st.subheader("Answer")
        st.write(response)