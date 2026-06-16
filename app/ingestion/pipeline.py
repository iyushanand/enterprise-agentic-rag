import os
import hashlib
from pathlib import Path
from pinecone import Pinecone, ServerlessSpec
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from app.config import settings
from app.db import insert_chunk, init_db

def get_embeddings():
    """Factory function for embeddings based on API key availability and preferences."""
    if settings.EMBEDDING_PROVIDER == "openai" and settings.OPENAI_API_KEY and "YOUR_OPENAI_API" not in settings.OPENAI_API_KEY:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=settings.OPENAI_API_KEY
        )
    else:
        # Fallback to Sentence Transformers
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_pinecone_client():
    """Initializes and returns Pinecone client."""
    if not settings.PINECONE_API_KEY or "YOUR_PINECONE_API" in settings.PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is not configured in .env file.")
    return Pinecone(api_key=settings.PINECONE_API_KEY)

def init_pinecone_index(pc: Pinecone):
    """Checks if Pinecone index exists, creates it if not."""
    index_name = settings.PINECONE_INDEX_NAME
    dimension = settings.get_embedding_dimension()
    
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing_indexes:
        print(f"Index '{index_name}' does not exist. Creating serverless index...")
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.PINECONE_CLOUD,
                region=settings.PINECONE_REGION
            )
        )
        print(f"Index '{index_name}' successfully created.")
    else:
        print(f"Index '{index_name}' already exists.")

def ingest_document(file_path: Path) -> dict:
    """Loads, chunks, embeds, and upserts a document to Pinecone and SQLite."""
    # Ensure database is initialized
    init_db()
    
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found at {file_path}")
        
    doc_name = file_path.name
    suffix = file_path.suffix.lower()
    
    # 1. Load document
    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
        docs = loader.load()
    elif suffix in (".txt", ".md"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        docs = loader.load()
    else:
        raise ValueError(f"Unsupported file format: {suffix}")
        
    if not docs:
        return {"status": "error", "message": "Document is empty or could not be loaded."}
        
    # 2. Chunk document
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(docs)
    num_chunks = len(chunks)
    print(f"Ingesting {doc_name}: Split into {num_chunks} chunks.")
    
    if num_chunks == 0:
        return {"status": "error", "message": "No text content found in document."}
        
    # 3. Setup embeddings and Pinecone
    embeddings_model = get_embeddings()
    pc = get_pinecone_client()
    init_pinecone_index(pc)
    index = pc.Index(settings.PINECONE_INDEX_NAME)
    
    # 4. Generate embeddings and upsert in batches
    batch_size = 100
    upsert_data = []
    
    for i in range(0, num_chunks, batch_size):
        batch_chunks = chunks[i:i + batch_size]
        texts = [chunk.page_content for chunk in batch_chunks]
        embeddings = embeddings_model.embed_documents(texts)
        
        for idx, (chunk, embedding) in enumerate(zip(batch_chunks, embeddings)):
            global_idx = i + idx
            
            # Generate deterministic chunk ID using hash
            text_hash = hashlib.md5(chunk.page_content.encode("utf-8")).hexdigest()
            chunk_id = f"{doc_name}_{global_idx}_{text_hash[:8]}"
            
            # Form metadata
            page = chunk.metadata.get("page", 0) + 1  # 1-indexed for reader friendliness
            metadata = {
                "text": chunk.page_content,
                "source": doc_name,
                "page": page,
                "doc_type": suffix
            }
            
            # SQLite insertion for local keyword/BM25
            insert_chunk(chunk_id, doc_name, global_idx, chunk.page_content, metadata)
            
            # Prepare Pinecone upsert tuple
            upsert_data.append((chunk_id, embedding, metadata))
            
        # Execute upsert to Pinecone
        if upsert_data:
            index.upsert(vectors=upsert_data)
            upsert_data = []
            
    print(f"Successfully ingested {doc_name} into SQLite and Pinecone.")
    return {
        "status": "success",
        "document_name": doc_name,
        "chunks_count": num_chunks
    }
