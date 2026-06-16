import time
from crewai.tools import BaseTool
from app.retrieval.hybrid_search import hybrid_search
from app.observability.tracer import log_agent_step

class VectorSearchTool(BaseTool):
    name: str = "Vector Search Tool"
    description: str = (
        "Search for semantic information in company documents, manuals, standard operating procedures (SOPs), "
        "or policy guides. Input should be a descriptive query search string."
    )
    
    def _run(self, query: str) -> str:
        start_time = time.time()
        try:
            results = hybrid_search(query)
            if not results:
                formatted_output = "No matching document chunks found."
            else:
                formatted_chunks = []
                for idx, r in enumerate(results):
                    formatted_chunks.append(
                        f"[{idx+1}] Source: {r['source']} (Page {r['page']})\n"
                        f"Content: {r['text']}\n"
                        f"RRF Score: {r['rrf_score']:.4f}\n"
                    )
                formatted_output = "\n---\n".join(formatted_chunks)
        except Exception as e:
            formatted_output = f"Error performing vector search: {str(e)}"
            
        duration = time.time() - start_time
        log_agent_step("Retriever Agent", self.name, {"query": query}, formatted_output, duration)
        return formatted_output
