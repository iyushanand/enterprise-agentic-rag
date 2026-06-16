import os
import json
import time
from pathlib import Path
from datetime import datetime
from app.config import settings

# Setup logs directory
project_root = settings.PROJECT_ROOT
logs_dir = project_root / "logs"
logs_dir.mkdir(parents=True, exist_ok=True)
log_file_path = logs_dir / "run.jsonl"

def setup_langsmith():
    """Configures LangChain environment variables to enable LangSmith tracing if enabled."""
    if settings.LANGCHAIN_TRACING_V2 == "true" and settings.LANGCHAIN_API_KEY:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
        print("LangSmith tracing enabled.")
    else:
        # Explicitly turn off tracing if key is absent
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

def log_agent_step(agent_name: str, tool_name: str, inputs: dict | str, outputs: str, duration_sec: float):
    """Logs an individual agent execution step to a local JSONL file for auditability."""
    log_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "agent": agent_name,
        "tool": tool_name,
        "inputs": inputs,
        "output_length": len(outputs) if outputs else 0,
        "output_preview": outputs[:300] + "..." if len(outputs) > 300 else outputs,
        "latency_sec": round(duration_sec, 3)
    }
    
    try:
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"Failed to write agent step to log file: {e}")

def read_logs(limit: int = 50) -> list[dict]:
    """Reads the last N lines from the local JSONL log file."""
    if not log_file_path.exists():
        return []
        
    logs = []
    try:
        with open(log_file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    logs.append(json.loads(line))
        return logs[-limit:]
    except Exception as e:
        print(f"Failed to read logs: {e}")
        return []

def clear_logs():
    """Truncates the log file."""
    if log_file_path.exists():
        try:
            with open(log_file_path, "w", encoding="utf-8") as f:
                f.write("")
        except Exception as e:
            print(f"Failed to clear logs: {e}")
