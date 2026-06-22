from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from dotenv import load_dotenv

load_dotenv()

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
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Vector DB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="vectorstore"
)

print("RAG system ready 🚀")

# 🔍 CHAT MODE
while True:
    query = input("\nAsk question (type 'exit'): ")

    if query.lower() == "exit":
        break

    results = vectorstore.similarity_search(query, k=3)

    print("\nAnswer from document:\n")
    for r in results:
        print(r.page_content)
        print("-----")