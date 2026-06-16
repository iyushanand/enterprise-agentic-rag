import time
import json
from crewai.tools import BaseTool
from app.db import get_db_connection
from app.observability.tracer import log_agent_step

class SQLQueryTool(BaseTool):
    name: str = "SQL Query Tool"
    description: str = (
        "Execute read-only SQL SELECT queries against the internal support ticketing database.\n"
        "The database contains a single table named 'tickets'.\n"
        "Table schema: \n"
        " - id (INTEGER PRIMARY KEY)\n"
        " - title (TEXT) - title of the ticket\n"
        " - status (TEXT) - current status ('Open', 'In Progress', 'Resolved')\n"
        " - owner (TEXT) - name of the employee assigned to the ticket\n"
        " - priority (TEXT) - priority level ('Low', 'Medium', 'High', 'Critical')\n"
        " - created_date (TEXT) - timestamp in format 'YYYY-MM-DD HH:MM:SS'\n"
        " - description (TEXT) - text describing the support issue\n"
        "Input must be a clean, valid SQL SELECT query."
    )
    
    def _run(self, query: str) -> str:
        # Basic sanitization
        query_clean = query.strip().strip('`').strip()
        lower_query = query_clean.lower()
        
        # Safety validations
        if not lower_query.startswith("select"):
            return "Error: SQLQueryTool only supports SELECT queries. Modify operations are strictly prohibited."
            
        forbidden_keywords = ["insert", "update", "delete", "drop", "alter", "create", "replace", "truncate", "grant", "revoke"]
        for kw in forbidden_keywords:
            if kw in lower_query:
                # Basic check for standalone keywords
                return f"Error: Security violation. Modify keyword '{kw}' detected."
                
        start_time = time.time()
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(query_clean)
            rows = cursor.fetchall()
            
            # Fetch column headers
            columns = [desc[0] for desc in cursor.description]
            
            results = []
            for row in rows:
                results.append(dict(zip(columns, row)))
                
            conn.close()
            
            if not results:
                formatted_output = "Query executed successfully. 0 records returned."
            else:
                formatted_output = json.dumps(results, indent=2)
        except Exception as e:
            formatted_output = f"SQL Exception: {str(e)}"
            
        duration = time.time() - start_time
        log_agent_step("SQL Agent", self.name, {"query": query_clean}, formatted_output, duration)
        return formatted_output
