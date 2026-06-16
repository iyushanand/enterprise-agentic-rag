import shutil
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.db import init_db
from app.ingestion.pipeline import ingest_document
from app.agents.crew import run_agentic_rag
from app.observability.tracer import read_logs, clear_logs

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize SQLite database schema and seed data on startup
    try:
        init_db()
        print("SQLite database successfully initialized/verified.")
    except Exception as e:
        print(f"Error during SQLite startup initialization: {e}")
    yield

app = FastAPI(
    title="Enterprise Agentic RAG Knowledge Assistant API",
    description="Multi-agent orchestration backend using FastAPI, CrewAI, Pinecone, and SQLite.",
    version="1.0.0",
    lifespan=lifespan
)

# Request schema for /query
class QueryRequest(BaseModel):
    query: str

@app.get("/health")
def health_check():
    """Simple system health diagnostic check."""
    # Check if DB is reachable
    db_ok = False
    try:
        from app.db import get_db_connection
        conn = get_db_connection()
        conn.execute("SELECT 1")
        conn.close()
        db_ok = True
    except Exception:
        pass
        
    return {
        "status": "healthy",
        "database_connected": db_ok,
        "embeddings_provider": settings.EMBEDDING_PROVIDER,
        "openai_configured": bool(settings.OPENAI_API_KEY and "YOUR_OPENAI" not in settings.OPENAI_API_KEY),
        "pinecone_configured": bool(settings.PINECONE_API_KEY and "YOUR_PINECONE" not in settings.PINECONE_API_KEY)
    }

@app.post("/ingest")
async def upload_and_ingest(file: UploadFile = File(...)):
    """Uploads a PDF or TXT document and triggers the chunking/indexing pipeline."""
    # Ensure local uploads directory exists
    uploads_dir = settings.PROJECT_ROOT / "data" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = uploads_dir / file.filename
    
    try:
        # Save file to disk
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Run ingestion
        result = ingest_document(file_path)
        
        if result["status"] == "success":
            return result
        else:
            raise HTTPException(status_code=500, detail=result["message"])
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.post("/query")
def query_agentic_rag(request: QueryRequest):
    """Submits a user query to the multi-agent crew and returns the structured response."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
        
    try:
        response = run_agentic_rag(request.query)
        return response
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent orchestration failed: {str(e)}")

@app.get("/logs")
def get_system_logs(limit: int = 50):
    """Retrieve recent agent step execution logs for the Streamlit trace inspector."""
    return read_logs(limit)

@app.post("/logs/clear")
def clear_system_logs():
    """Wipe current agent logs file."""
    clear_logs()
    return {"status": "success", "message": "Execution logs cleared."}
