import os
from pathlib import Path
from dotenv import load_dotenv

# Load env variables from root directory
project_root = Path(__file__).resolve().parent.parent
dotenv_path = project_root / ".env"
load_dotenv(dotenv_path=dotenv_path)

class Settings:
    # Basic Configs
    PROJECT_ROOT: Path = project_root
    
    # OpenAI Settings
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL_NAME: str = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
    
    # Pinecone Settings
    PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
    PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "enterprise-rag-index")
    PINECONE_CLOUD: str = os.getenv("PINECONE_CLOUD", "aws")
    PINECONE_REGION: str = os.getenv("PINECONE_REGION", "us-east-1")
    
    # Embedding Configuration ("openai" or "huggingface")
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
    
    # SQLite Database Configuration
    SQLITE_DB_PATH: str = os.getenv("SQLITE_DB_PATH", "data/ticketing.db")
    
    # Observability
    LANGCHAIN_TRACING_V2: str = os.getenv("LANGCHAIN_TRACING_V2", "false").lower()
    LANGCHAIN_API_KEY: str = os.getenv("LANGCHAIN_API_KEY", "")
    LANGCHAIN_PROJECT: str = os.getenv("LANGCHAIN_PROJECT", "enterprise-agentic-rag")

    @property
    def db_absolute_path(self) -> Path:
        # Resolves SQLite path relative to project root
        db_p = Path(self.SQLITE_DB_PATH)
        if db_p.is_absolute():
            return db_p
        return self.PROJECT_ROOT / db_p

    def get_embedding_dimension(self) -> int:
        if self.EMBEDDING_PROVIDER == "openai":
            return 1536  # text-embedding-3-small
        else:
            return 384   # sentence-transformers/all-MiniLM-L6-v2

settings = Settings()
