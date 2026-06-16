from pydantic import BaseModel, Field
from typing import List, Optional

class QueryResponse(BaseModel):
    """Structured response schema returned by the Enterprise Agentic RAG assistant."""
    answer: str = Field(
        ..., 
        description="The synthesized, grounded response answering the user's question based on retrieved document context and SQL ticketing data."
    )
    sources: List[str] = Field(
        ..., 
        description="List of source document filenames, pages, or ticket references used to construct the answer."
    )
    confidence: float = Field(
        ..., 
        description="A confidence score between 0.0 and 1.0 showing how grounded, complete, and reliable the answer is based on the sources."
    )
    suggested_action: Optional[str] = Field(
        None, 
        description="Optional recommendations or actionable next steps (e.g., 'Escalate ticket to John Doe', 'Apply security patch on staging environment')."
    )
