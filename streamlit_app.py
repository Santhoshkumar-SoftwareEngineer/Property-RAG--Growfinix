import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

st.title("🏠 Property Document RAG Chatbot")

# Load PDF
loader = PyPDFLoader("data/property.pdf")
documents = loader.load()

# Split
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Vector DB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="vectorstore"
)

st.write("System ready 🚀 Ask your question below")

query = st.text_input("Enter your question:")

if query:
    results = vectorstore.similarity_search(query, k=3)

    st.subheader("Answer from document:")

    for r in results:
        st.write(r.page_content)