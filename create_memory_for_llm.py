import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# Step 1: Load raw PDF(s)
# Relative path - place your PDFs inside a 'data' folder in the same directory as this script
DATA_PATH = "data"

def load_pdf_files(data):
    loader = DirectoryLoader(data,
                             glob="*.pdf",
                             loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents

print("📄 Loading PDF files...")
documents = load_pdf_files(data=DATA_PATH)
print(f"✅ Loaded {len(documents)} page(s) from PDFs.")


# Step 2: Create Chunks
def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,
                                                   chunk_overlap=50)
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks

print("✂️  Splitting into chunks...")
text_chunks = create_chunks(extracted_data=documents)
print(f"✅ Created {len(text_chunks)} text chunk(s).")


# Step 3: Create Vector Embeddings
def get_embedding_model():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embedding_model

print("🔢 Loading embedding model...")
embedding_model = get_embedding_model()


# Step 4: Store embeddings in FAISS
DB_FAISS_PATH = "vectorstore/db_faiss"
os.makedirs("vectorstore", exist_ok=True)

print("💾 Creating and saving FAISS vector store...")
db = FAISS.from_documents(text_chunks, embedding_model)
db.save_local(DB_FAISS_PATH)
print(f"✅ Done! Vector store saved to '{DB_FAISS_PATH}'.")
