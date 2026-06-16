import time
from crewai.tools import BaseTool
from app.observability.tracer import log_agent_step

class CreateReportTool(BaseTool):
    name: str = "Create Report Tool"
    description: str = (
        "Generate a structured audit report summarizing investigation details, retrieved document context, "
        "ticketing records status, and an action recommendation.\n"
        "Parameters to supply: report_title (str), synthesized_findings (str), ticketing_summary (str), suggested_action (str)."
    )
    
    def _run(self, report_title: str, synthesized_findings: str, ticketing_summary: str, suggested_action: str) -> str:
        start_time = time.time()
        
        report = (
            f"# ENTERPRISE AUDIT REPORT: {report_title.upper()}\n"
            f"Generated: System Agent\n\n"
            f"## 1. Executive Summary & Findings\n"
            f"{synthesized_findings}\n\n"
            f"## 2. Ticket Audit Records (Database SQL)\n"
            f"{ticketing_summary}\n\n"
            f"## 3. Recommended Resolution Plan\n"
            f"{suggested_action}\n"
        )
        
        duration = time.time() - start_time
        log_agent_step(
            "Report Agent", 
            self.name, 
            {
                "report_title": report_title,
                "suggested_action": suggested_action
            }, 
            report, 
            duration
        )
        return report
