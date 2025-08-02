import os
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings  # ✅ Updated import
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load .env variables
load_dotenv()

def load_documents():
    data_path = os.path.join("data", "docs")
    loaders = []

    print(f"🔍 Looking for documents in {data_path}...")

    loaders.append(DirectoryLoader(data_path, glob="**/*.txt", loader_cls=TextLoader))
    loaders.append(DirectoryLoader(data_path, glob="**/*.pdf", loader_cls=PyPDFLoader))

    docs = []
    for loader in loaders:
        try:
            loaded = loader.load()
            print(f"📄 Loaded {len(loaded)} documents from {data_path}")
            docs.extend(loaded)
        except Exception as e:
            print(f"⚠️ Error loading documents: {e}")

    if not docs:
        print("⚠️ No documents found in data/docs/. Please add files to embed.")
    return docs

def split_documents(documents):
    print(f"✂️ Splitting {len(documents)} documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    print(f"🧩 Created {len(chunks)} text chunks.")
    return chunks

def build_faiss_index():
    print("🚀 Starting FAISS index build...")

    raw_docs = load_documents()
    if not raw_docs:
        print("❌ No documents to process. Exiting.")
        return

    split_docs = split_documents(raw_docs)

    print(f"🧠 Embedding {len(split_docs)} chunks using OpenAIEmbeddings...")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        print("❌ OPENAI_API_KEY not found in environment. Please check your .env file.")
        return

    embeddings = OpenAIEmbeddings(api_key=openai_api_key)

    vectorstore = FAISS.from_documents(split_docs, embeddings)

    index_path = os.path.join("rag", "faiss_index")
    os.makedirs(index_path, exist_ok=True)
    vectorstore.save_local(index_path)

    print(f"✅ FAISS index successfully saved to '{index_path}'")

if __name__ == "__main__":
    build_faiss_index()
