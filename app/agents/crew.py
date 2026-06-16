import json
from crewai import Agent, Task, Crew, Process, LLM

from app.config import settings
from app.schemas.models import QueryResponse
from app.tools.vector_search_tool import VectorSearchTool
from app.tools.sql_tool import SQLQueryTool
from app.tools.report_tool import CreateReportTool
from app.observability.tracer import setup_langsmith

def get_llm():
    """Initializes the standard CrewAI Chat LLM using the native CrewAI LLM class."""
    if not settings.OPENAI_API_KEY or "YOUR_OPENAI_API" in settings.OPENAI_API_KEY:
        raise ValueError(
            "OpenAI API Key is missing. Please configure OPENAI_API_KEY in your .env file."
        )
    
    return LLM(
        model=settings.OPENAI_MODEL_NAME,
        api_key=settings.OPENAI_API_KEY,
        temperature=0.0
    )

def run_agentic_rag(query: str) -> QueryResponse:
    """Orchestrates the multi-agent CrewAI system to answer user queries with hybrid contexts."""
    # 1. Wire up LangSmith if configured
    setup_langsmith()
    
    # 2. Get LLM instance
    llm = get_llm()
    
    # 3. Instantiate Tools
    vector_search = VectorSearchTool()
    sql_query = SQLQueryTool()
    create_report = CreateReportTool()
    
    # 4. Define Agents
    planner = Agent(
        role="Lead Systems Planner",
        goal="Decompose complex user questions into sub-tasks and identify necessary database/document searches.",
        backstory=(
            "You are a master planner. Your job is to analyze the user's inquiry, figure out what documentations "
            "need to be queried via semantic search, and what database tables/records need to be retrieved via SQL."
        ),
        verbose=True,
        llm=llm,
        allow_delegation=False
    )
    
    retriever = Agent(
        role="Document Retrieval Specialist",
        goal="Search and locate relevant policies, guidelines, and SOP details from the knowledge base.",
        backstory=(
            "You are an expert at information retrieval. You use the Vector Search Tool to fetch "
            "matching document clauses. You summarize retrieved segments accurately."
        ),
        verbose=True,
        llm=llm,
        tools=[vector_search],
        allow_delegation=False
    )
    
    sql_agent = Agent(
        role="Ticketing System Auditor",
        goal="Query support ticket records from the internal SQL database to inspect system status and user assignments.",
        backstory=(
            "You are a database query expert. You use the SQL Query Tool to lookup support tickets, "
            "filtering by title, status, owner, priority, and descriptions. You return clean structured results."
        ),
        verbose=True,
        llm=llm,
        tools=[sql_query],
        allow_delegation=False
    )
    
    analyst = Agent(
        role="Senior Technical Analyst",
        goal="Synthesize raw document context and ticketing database rows into a final grounded answer.",
        backstory=(
            "You are an analytical powerhouse. You examine policies against ticket details. "
            "You use the Create Report Tool to format structured documents, then compile the final answer "
            "ensuring everything is grounded in sources. You estimate your confidence and outline a suggested action."
        ),
        verbose=True,
        llm=llm,
        tools=[create_report],
        allow_delegation=False
    )
    
    # 5. Define Tasks
    planning_task = Task(
        description=(
            "Analyze the user's question: '{query}'.\n"
            "Formulate a search plan. CRITICAL: Combine all information requirements into a single, "
            "consolidated search query string (e.g., merging CPU spike keywords, ownership, and troubleshooting keywords). "
            "Do NOT plan multiple search queries."
        ),
        expected_output="A search plan featuring a single, consolidated search query string.",
        agent=planner
    )
    
    retrieval_task = Task(
        description=(
            "Using the plan, execute the Vector Search Tool EXACTLY ONCE using the single consolidated "
            "search query string. Do NOT run multiple separate searches.\n"
            "Extract the relevant clauses and note the source filename and page numbers for citation."
        ),
        expected_output="Summarized document segments with page and file citations from a single search.",
        agent=retriever
    )
    
    sql_task = Task(
        description=(
            "Query the SQLite ticketing database using the SQL Query Tool.\n"
            "Fetch ticket records relevant to: '{query}'.\n"
            "List critical details like ticket ID, title, status, priority, and owner."
        ),
        expected_output="JSON/text block of matching ticket records.",
        agent=sql_agent
    )
    
    synthesis_task = Task(
        description=(
            "Review the document findings and the ticket records retrieved for: '{query}'.\n"
            "Formulate the final response. Use the Create Report Tool to structure a detailed report.\n"
            "Then, synthesize the final validated output.\n"
            "CRITICAL: The final answer must contain ONLY the direct response to the query and the exact, "
            "step-by-step troubleshooting/remediation steps to resolve the issue. Omit all conversational intros, "
            "verbose analysis, or generic warnings. Just provide the direct answer and the steps to resolve.\n"
            "Ensure the answer is strictly grounded in the retrieved sources (cite specific documents/pages/tickets).\n"
            "Compute a confidence score based on documentation alignment.\n"
            "Formulate an action recommendation (suggested_action) containing only the direct resolution recommendation."
        ),
        expected_output="A structured report and final synthesized output.",
        agent=analyst,
        output_pydantic=QueryResponse
    )
    
    # 6. Initialize Crew
    crew = Crew(
        agents=[planner, retriever, sql_agent, analyst],
        tasks=[planning_task, retrieval_task, sql_task, synthesis_task],
        process=Process.sequential,
        verbose=True
    )
    
    # 7. Execute Crew
    result = crew.kickoff(inputs={"query": query})
    
    # 8. Retrieve structured Pydantic response
    if hasattr(result, 'pydantic') and result.pydantic:
        return result.pydantic
    else:
        # Fallback if structure parsing issues arise
        try:
            raw_str = result.raw
            # Remove markdown JSON wrapping if present
            if raw_str.startswith("```json"):
                raw_str = raw_str.split("```json")[1].split("```")[0].strip()
            elif raw_str.startswith("```"):
                raw_str = raw_str.split("```")[1].split("```")[0].strip()
                
            data = json.loads(raw_str)
            return QueryResponse(**data)
        except Exception as e:
            # Absolute fallback
            return QueryResponse(
                answer=str(result),
                sources=["System Fallback Parser"],
                confidence=0.5,
                suggested_action="Check logs/run.jsonl for raw agent outputs."
            )
