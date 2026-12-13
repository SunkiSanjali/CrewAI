"""CrewAI Project API.

Exposes ten CrewAI projects rebuilt from the original Colab notebooks as JSON
endpoints: Projects 1-4 are Crews (Agent/Task/Crew), projects 5-10 are Flows
(Flow with @start/@listen/@router). The Gemini LLM key is loaded from .env.

Run locally:
    python app.py
    uvicorn app:app --port 8000
"""

import asyncio
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

load_dotenv()

import pandas as pd
import requests
import uvicorn
from bs4 import BeautifulSoup
from crewai import Agent, Crew, LLM, Process, Task
from crewai.flow.flow import Flow, and_, listen, or_, router, start
from crewai.tools import BaseTool
from crewai_tools import ScrapeWebsiteTool
from duckduckgo_search import DDGS
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AnyHttpUrl, BaseModel, Field, model_validator

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CrewAI Project API", version="1.0.0")


# ---------------------------------------------------------------------------
# LLM + retry
# ---------------------------------------------------------------------------

def create_llm() -> LLM:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GEMINI_API_KEY is not configured. Set it in .env",
        )
    return LLM(model="gemini/gemini-3.8-flash", api_key=api_key)


def prompt_llm(llm: LLM, prompt: str, max_attempts: int = 3) -> str:
    """Call the LLM, retrying up to max_attempts on temporary failures."""
    last_error: str | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = llm.call([{"role": "user", "content": prompt}])
            return str(response)
        except Exception as exc:  # noqa: BLE001 - surface as HTTP error
            last_error = str(exc)
            message = last_error.lower()
            temporary = any(
                token in message
                for token in ("503", "rate limit", "ratelimit", "quota", "timeout", "unavailable")
            )
            if attempt == max_attempts or not temporary:
                break
            time.sleep(1.5 * attempt)
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"LLM call failed after {max_attempts} attempts: {last_error}",
    )


def execute_crew_with_retry(crew: Crew, max_attempts: int = 3) -> Any:
    last_error: str | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return crew.kickoff()
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            message = last_error.lower()
            temporary = any(
                token in message
                for token in ("503", "rate limit", "ratelimit", "quota", "timeout", "unavailable")
            )
            if attempt == max_attempts or not temporary:
                break
            time.sleep(1.5 * attempt)
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Crew execution failed after {max_attempts} attempts: {last_error}",
    )


def crew_output_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    raw = getattr(result, "raw", None)
    return str(raw if raw is not None else result)


def save_artifact(project_number: int, slug: str, content: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    unique = uuid.uuid4().hex[:8]
    filename = f"p{project_number}_{slug}_{stamp}_{unique}.txt"
    path = ARTIFACTS_DIR / filename
    path.write_text(content, encoding="utf-8")
    return str(path)


def json_artifact(project_number: int, slug: str, data: Any) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    unique = uuid.uuid4().hex[:8]
    filename = f"p{project_number}_{slug}_{stamp}_{unique}.json"
    path = ARTIFACTS_DIR / filename
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# Web search tool (projects 1, 2, 10)
# ---------------------------------------------------------------------------

class WebSearchTool(BaseTool):
    name: str = "web_search"
    description: str = "Search the public web and return concise snippets."

    def _run(self, query: str) -> str:
        try:
            with DDGS() as search:
                results = list(search.text(query, max_results=5))
            return "\n".join(
                f"{item.get('title', '')}: {item.get('body', '')} ({item.get('href', '')})"
                for item in results
            ) or "No search results found."
        except Exception as exc:
            raise RuntimeError("Web search failed.") from exc


# ---------------------------------------------------------------------------
# Pydantic request models (with examples for /docs)
# ---------------------------------------------------------------------------

class BlogRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500, json_schema_extra={"example": "The rise of remote work"})


class CompetitorRequest(BaseModel):
    competitor_urls: list[AnyHttpUrl] = Field(
        min_length=1,
        max_length=3,
        json_schema_extra={"example": ["https://example-competitor-a.com", "https://example-competitor-b.com"]},
    )


class MeetingRequest(BaseModel):
    transcript: str = Field(
        min_length=20,
        max_length=100_000,
        json_schema_extra={"example": "Thanks everyone for joining. Action: Sarah to draft the proposal by Friday."},
    )


class DataReportRequest(BaseModel):
    csv_text: str = Field(
        min_length=5,
        max_length=1_000_000,
        json_schema_extra={"example": "date,revenue,region\n2024-01-01,1000,US\n2024-01-02,1200,EU"},
    )


class SupportRequest(BaseModel):
    ticket: str = Field(
        min_length=5,
        max_length=20_000,
        json_schema_extra={"example": "I cannot reset my password."},
    )


class ResumeRequest(BaseModel):
    resume_text: str = Field(min_length=30, max_length=50_000)
    job_description: str = Field(min_length=30, max_length=30_000)


class BugRequest(BaseModel):
    title: str = Field(min_length=3, max_length=500)
    body: str = Field(min_length=5, max_length=30_000)
    docs_url: AnyHttpUrl | None = None


class RepurposeRequest(BaseModel):
    article_url: AnyHttpUrl | None = None
    article_text: str | None = Field(default=None, min_length=50, max_length=100_000)

    @model_validator(mode="after")
    def _require_one_source(self) -> "RepurposeRequest":
        if not self.article_url and not self.article_text:
            raise ValueError("Provide article_url or article_text.")
        return self


class LeadRequest(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    website: AnyHttpUrl


class ApprovalRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    audience: str = Field(min_length=2, max_length=500)
    draft: str | None = Field(default=None, min_length=20, max_length=100_000)
    decision: Literal["approved", "revise"] | None = None
    feedback: str | None = Field(default=None, max_length=10_000)

    @model_validator(mode="after")
    def _validate_review_inputs(self) -> "ApprovalRequest":
        if self.draft and not self.decision:
            raise ValueError("decision is required when a draft is provided.")
        if self.decision and not self.draft:
            raise ValueError("draft is required when a decision is provided.")
        if self.decision == "revise" and not self.feedback:
            raise ValueError("feedback is required when decision is revise.")
        return self


# ---------------------------------------------------------------------------
# Validation -> 400
# ---------------------------------------------------------------------------

@app.exception_handler(RequestValidationError)
async def _validation_error_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in err.get("loc", [])), "message": err.get("msg")} for err in exc.errors()]
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": "invalid_input", "details": errors},
    )


# ---------------------------------------------------------------------------
# GET routes
# ---------------------------------------------------------------------------

@app.get("/")
def root() -> dict[str, str]:
    return {"service": "CrewAI Project API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Project 1 - Blog Post Crew (sequential: research -> write -> edit)
# ---------------------------------------------------------------------------

@app.post("/agent1")
def blog_post(request: BlogRequest) -> dict[str, Any]:
    """Produces a Markdown blog post from a topic."""
    llm = create_llm()

    researcher = Agent(
        role="Blog Researcher",
        goal="Find accurate, current information on the topic.",
        backstory="A careful web researcher who cites sources.",
        llm=llm,
        tools=[WebSearchTool()],
        verbose=False,
    )
    writer = Agent(
        role="Blog Writer",
        goal="Write a useful, well-structured blog draft.",
        backstory="A clear, engaging blog writer.",
        llm=llm,
        verbose=False,
    )
    editor = Agent(
        role="Blog Editor",
        goal="Improve clarity, tone, and factual consistency.",
        backstory="A precise editor.",
        llm=llm,
        verbose=False,
    )

    task_research = Task(
        description=f"Research this topic and return concise sourced facts: {request.topic}",
        expected_output="A short research brief with key facts.",
        agent=researcher,
    )
    task_write = Task(
        description=f"Write an approximately 600-word blog post about {request.topic} based on the research.",
        expected_output="A blog draft in Markdown.",
        agent=writer,
    )
    task_edit = Task(
        description="Edit the draft for clarity, consistent tone, and unsupported claims. Return only the final post.",
        expected_output="The finished Markdown blog post.",
        agent=editor,
    )

    crew = Crew(agents=[researcher, writer, editor], tasks=[task_research, task_write, task_edit], process=Process.sequential, verbose=False)
    blog = crew_output_text(execute_crew_with_retry(crew))
    artifact_path = save_artifact(1, "blog_post", blog)
    return {"project": 1, "result": {"blog_post": blog, "artifact": artifact_path}}


# ---------------------------------------------------------------------------
# Project 2 - Competitor Analysis Crew (hierarchical: scrape/price/news -> SWOT)
# ---------------------------------------------------------------------------

@app.post("/agent2")
def competitor_analysis(request: CompetitorRequest) -> dict[str, Any]:
    """Produces a hierarchical competitor analysis with a SWOT comparison."""
    llm = create_llm()
    urls = [str(url) for url in request.competitor_urls]
    url_list = ", ".join(urls)

    scraper = Agent(
        role="Site Scraper",
        goal="Extract useful public company information from competitor sites.",
        backstory="A diligent website analyst.",
        llm=llm,
        tools=[ScrapeWebsiteTool(website_url=url) for url in urls],
        verbose=False,
    )
    pricing = Agent(
        role="Pricing Analyst",
        goal="Compare public pricing and packaging across competitors.",
        backstory="A commercial analyst.",
        llm=llm,
        verbose=False,
    )
    news = Agent(
        role="News Analyst",
        goal="Find recent competitor developments.",
        backstory="A concise market researcher.",
        llm=llm,
        tools=[WebSearchTool()],
        verbose=False,
    )
    strategist = Agent(
        role="Strategist",
        goal="Synthesize findings into a comparative SWOT report.",
        backstory="A pragmatic strategy consultant.",
        llm=llm,
        verbose=False,
    )

    task_sites = Task(
        description=f"Review these competitor sites and report product, audience, and positioning: {url_list}",
        expected_output="Comparable site notes.",
        agent=scraper,
    )
    task_pricing = Task(
        description=f"Analyze pricing and packaging for: {url_list}. Note uncertainty where pricing is unavailable.",
        expected_output="A pricing comparison.",
        agent=pricing,
    )
    task_news = Task(
        description=f"Search for recent news about these companies: {url_list}",
        expected_output="A sourced news summary.",
        agent=news,
    )
    task_swot = Task(
        description="Create a concise Markdown report with competitor summaries and a comparative SWOT table.",
        expected_output="A Markdown competitor analysis report.",
        agent=strategist,
    )

    crew = Crew(
        agents=[scraper, pricing, news, strategist],
        tasks=[task_sites, task_pricing, task_news, task_swot],
        process=Process.hierarchical,
        manager_llm=llm,
        verbose=False,
    )
    report = crew_output_text(execute_crew_with_retry(crew))
    artifact_path = save_artifact(2, "competitor_analysis", report)
    return {"project": 2, "result": {"report": report, "artifact": artifact_path}}


# ---------------------------------------------------------------------------
# Project 3 - Meeting Notes Crew (parallel summary/actions/decisions -> format)
# ---------------------------------------------------------------------------

@app.post("/agent3")
def meeting_notes(request: MeetingRequest) -> dict[str, Any]:
    """Produces formatted meeting notes from a transcript."""
    llm = create_llm()
    transcript = request.transcript

    summarizer = Agent(role="Summarizer", goal="Summarize meetings in five lines", backstory="A concise note-taker.", llm=llm, verbose=False)
    action_finder = Agent(role="Action Finder", goal="Identify actions, owners, and due dates", backstory="A detail-focused coordinator.", llm=llm, verbose=False)
    decision_logger = Agent(role="Decision Logger", goal="Record explicit decisions", backstory="A precise meeting secretary.", llm=llm, verbose=False)
    formatter = Agent(role="Formatter", goal="Assemble readable meeting notes", backstory="An organized editor.", llm=llm, verbose=False)

    task_summary = Task(
        description=f"Summarize in exactly five lines:\n{transcript}",
        expected_output="A five-line summary.",
        agent=summarizer,
        async_execution=True,
    )
    task_actions = Task(
        description=f"Extract each action with owner and due date; mark unknown details as unspecified:\n{transcript}",
        expected_output="An action list with owners and due dates.",
        agent=action_finder,
        async_execution=True,
    )
    task_decisions = Task(
        description=f"List decisions explicitly made. Do not invent decisions:\n{transcript}",
        expected_output="A decision log.",
        agent=decision_logger,
        async_execution=True,
    )
    task_format = Task(
        description="Combine the three preceding results into polished Markdown with Summary, Actions, and Decisions headings.",
        expected_output="Complete meeting notes in Markdown.",
        agent=formatter,
        context=[task_summary, task_actions, task_decisions],
    )

    crew = Crew(
        agents=[summarizer, action_finder, decision_logger, formatter],
        tasks=[task_summary, task_actions, task_decisions, task_format],
        process=Process.sequential,
        verbose=False,
    )
    notes = crew_output_text(execute_crew_with_retry(crew))
    artifact_path = save_artifact(3, "meeting_notes", notes)
    return {"project": 3, "result": {"meeting_notes": notes, "artifact": artifact_path}}


# ---------------------------------------------------------------------------
# Project 4 - Data Report Crew (pandas stats -> findings -> review)
# ---------------------------------------------------------------------------

class CsvStats(BaseModel):
    rows: int
    columns: list[str]
    numeric_summary: dict[str, dict[str, float]]


@app.post("/agent4")
def data_report(request: DataReportRequest) -> dict[str, Any]:
    """Computes pandas statistics from CSV text and produces a reviewed findings report."""
    try:
        frame = pd.read_csv(StringIO(request.csv_text))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="csv_text must contain valid CSV data with a header row.") from exc
    if frame.empty or len(frame.columns) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="CSV data must contain at least one row and one column.")

    numeric = frame.select_dtypes(include="number").describe().to_dict()
    stats = CsvStats(
        rows=int(len(frame)),
        columns=[str(column) for column in frame.columns],
        numeric_summary={
            str(column): {str(key): float(value) for key, value in values.items() if pd.notna(value)}
            for column, values in numeric.items()
        },
    )

    llm = create_llm()
    analyst = Agent(role="Data Analyst", goal="Describe data statistics accurately", backstory="A rigorous quantitative analyst.", llm=llm, verbose=False)
    insight_writer = Agent(role="Insight Writer", goal="Select the three most useful findings", backstory="A business-focused analyst.", llm=llm, verbose=False)
    reviewer = Agent(role="Reviewer", goal="Check each reported number against source statistics", backstory="A skeptical data reviewer.", llm=llm, verbose=False)

    data_context = stats.model_dump_json()
    task_stats = Task(
        description=f"Analyze these pandas-computed CSV statistics and return the CsvStats structure only: {data_context}",
        expected_output="A CsvStats object.",
        agent=analyst,
        output_pydantic=CsvStats,
    )
    task_insight = Task(
        description=f"Write the top three useful findings from these verified statistics: {data_context}",
        expected_output="Three concise findings.",
        agent=insight_writer,
    )
    task_review = Task(
        description="Review the findings for numerical accuracy against the supplied statistics and return a short Markdown report.",
        expected_output="A checked Markdown report with the top three findings.",
        agent=reviewer,
        context=[task_stats, task_insight],
    )

    crew = Crew(agents=[analyst, insight_writer, reviewer], tasks=[task_stats, task_insight, task_review], process=Process.sequential, verbose=False)
    report = crew_output_text(execute_crew_with_retry(crew))
    stats_artifact = json_artifact(4, "csv_stats", stats.model_dump(mode="json"))
    report_artifact = save_artifact(4, "data_report", report)
    return {
        "project": 4,
        "result": {"stats": stats.model_dump(mode="json"), "report": report, "artifacts": {"stats": stats_artifact, "report": report_artifact}},
    }


# ---------------------------------------------------------------------------
# Project 5 - Customer Support Flow (categorize -> route -> resolve)
# ---------------------------------------------------------------------------

class SupportFlowState(BaseModel):
    ticket: str = ""
    category: str = ""
    priority: str = "normal"
    resolution: str = ""


class SupportFlow(Flow[SupportFlowState]):
    @start()
    def receive_ticket(self) -> str:
        return self.state.ticket

    @listen(receive_ticket)
    def categorize_ticket(self) -> str:
        llm = create_llm()
        result = prompt_llm(
            llm,
            f"Categorize this support ticket as billing, account_access, technical, feature, or other. Return only the category.\n\n{self.state.ticket}",
        )
        normalized = result.strip().lower()
        self.state.category = next((name for name in ("billing", "account_access", "technical", "feature") if name in normalized), "other")
        return self.state.category

    @router(categorize_ticket)
    def route_by_category(self) -> str:
        return self.state.category if self.state.category in ("billing", "account_access") else "other"

    @listen("billing")
    def prioritize_billing(self) -> str:
        self.state.priority = "high"
        return "billing"

    @listen("account_access")
    def prioritize_account_access(self) -> str:
        self.state.priority = "high"
        return "account_access"

    @listen("other")
    def prioritize_other(self) -> str:
        self.state.priority = "normal"
        return "other"

    @listen(or_(prioritize_billing, prioritize_account_access, prioritize_other))
    def resolve_ticket(self) -> dict[str, str]:
        llm = create_llm()
        agent = Agent(
            role="Support Specialist",
            goal="Resolve the customer's ticket clearly and safely.",
            backstory="A helpful support specialist.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=f"Write a concise resolution for this {self.state.category} ticket (priority: {self.state.priority}): {self.state.ticket}",
            expected_output="A customer-ready resolution.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.resolution = crew_output_text(execute_crew_with_retry(crew))
        return {"category": self.state.category, "priority": self.state.priority, "resolution": self.state.resolution}


@app.post("/agent5")
def customer_support(request: SupportRequest) -> dict[str, Any]:
    result = SupportFlow().kickoff(inputs={"ticket": request.ticket})
    if isinstance(result, BaseModel):
        result = result.model_dump(mode="json")
    artifact_path = save_artifact(5, "support_resolution", str(result))
    return {"project": 5, "result": {**result, "artifact": artifact_path}}


# ---------------------------------------------------------------------------
# Project 6 - Resume Screening Flow (score -> shortlist summary / rejection email)
# ---------------------------------------------------------------------------

class ResumeFlowState(BaseModel):
    resume_text: str = ""
    job_description: str = ""
    score: int = 0
    decision: str = ""
    summary: str = ""
    rejection_email: str = ""


class ResumeFlow(Flow[ResumeFlowState]):
    @start()
    def load_resume(self) -> str:
        return self.state.resume_text

    @listen(load_resume)
    def score_resume(self) -> int:
        llm = create_llm()
        response = prompt_llm(
            llm,
            f"Score the resume's fit to the job description from 0 to 10. Return exactly one integer.\nJOB:\n{self.state.job_description}\nRESUME:\n{self.state.resume_text}",
        )
        match = re.search(r"\b(10|[0-9])\b", response)
        if not match:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Resume scorer did not return a valid 0–10 integer. Please retry.",
            )
        self.state.score = int(match.group(1))
        return self.state.score

    @router(score_resume)
    def check_score(self) -> str:
        self.state.decision = "shortlist" if self.state.score >= 7 else "reject"
        return self.state.decision

    @listen("shortlist")
    def summarize_candidate(self) -> str:
        llm = create_llm()
        agent = Agent(
            role="Recruiting Analyst",
            goal="Summarize candidate strengths and gaps against the role.",
            backstory="A fair, evidence-based recruiter.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=f"Summarize strengths and gaps for this resume against the job description.\nJOB: {self.state.job_description}\nRESUME: {self.state.resume_text}",
            expected_output="A concise strengths-and-gaps summary.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.summary = crew_output_text(execute_crew_with_retry(crew))
        return self.state.summary

    @listen("reject")
    def draft_rejection(self) -> str:
        llm = create_llm()
        agent = Agent(
            role="Recruiter",
            goal="Draft a kind, professional rejection email.",
            backstory="A considerate recruiting communicator.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description="Write a brief, polite rejection email for an applicant. Do not make claims about the candidate that were not provided.",
            expected_output="A ready-to-send rejection email.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.rejection_email = crew_output_text(execute_crew_with_retry(crew))
        return self.state.rejection_email

    @listen(or_(summarize_candidate, draft_rejection))
    def save_results(self) -> dict[str, Any]:
        response: dict[str, Any] = {"score": self.state.score, "decision": self.state.decision}
        key = "summary" if self.state.decision == "shortlist" else "rejection_email"
        response[key] = self.state.summary if self.state.decision == "shortlist" else self.state.rejection_email
        return response


@app.post("/agent6")
def resume_screening(request: ResumeRequest) -> dict[str, Any]:
    result = ResumeFlow().kickoff(inputs=request.model_dump())
    if isinstance(result, BaseModel):
        result = result.model_dump(mode="json")
    artifact_path = save_artifact(6, "resume_screening", str(result))
    return {"project": 6, "result": {**result, "artifact": artifact_path}}


# ---------------------------------------------------------------------------
# Project 7 - Bug Triage Flow (classify -> bug/feature/question crew)
# ---------------------------------------------------------------------------

class BugFlowState(BaseModel):
    title: str = ""
    body: str = ""
    docs_url: str = ""
    issue_type: str = ""
    label: str = ""
    comment: str = ""


class BugFlow(Flow[BugFlowState]):
    @start()
    def read_issue(self) -> str:
        return f"{self.state.title}\n{self.state.body}"

    @listen(read_issue)
    def classify_issue(self) -> str:
        llm = create_llm()
        result = prompt_llm(
            llm,
            f"Classify this issue as bug, feature, or question. Return only one label.\n{self.state.title}\n{self.state.body}",
        ).lower()
        self.state.issue_type = next((kind for kind in ("bug", "feature", "question") if kind in result), "question")
        return self.state.issue_type

    @router(classify_issue)
    def route_type(self) -> str:
        return self.state.issue_type

    @listen("bug")
    def bug_crew(self) -> str:
        self.state.label = "bug"
        llm = create_llm()
        agent = Agent(
            role="Bug Triage Analyst",
            goal="Assess severity and make reproduction steps actionable.",
            backstory="An experienced software triager.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=f"Assess severity and list reproduction steps based only on this report.\n{self.state.title}\n{self.state.body}",
            expected_output="Severity and reproduction steps.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.comment = crew_output_text(execute_crew_with_retry(crew))
        return self.state.comment

    @listen("feature")
    def feature_crew(self) -> str:
        self.state.label = "feature"
        llm = create_llm()
        agent = Agent(
            role="Product Analyst",
            goal="Turn feature requests into clear user stories.",
            backstory="A product analyst.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=f"Write a concise user story and acceptance criteria for this request: {self.state.title}\n{self.state.body}",
            expected_output="User story and acceptance criteria.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.comment = crew_output_text(execute_crew_with_retry(crew))
        return self.state.comment

    @listen("question")
    def answer_crew(self) -> str:
        self.state.label = "question"
        llm = create_llm()
        tools = [ScrapeWebsiteTool(website_url=self.state.docs_url)] if self.state.docs_url else []
        agent = Agent(
            role="Documentation Support",
            goal="Answer the issue using the supplied documentation when available.",
            backstory="A careful technical support engineer.",
            llm=llm,
            tools=tools,
            verbose=False,
        )
        task = Task(
            description=f"Answer this question. Use the documentation tool if available and say when details are uncertain.\n{self.state.title}\n{self.state.body}\nDocs: {self.state.docs_url or 'not supplied'}",
            expected_output="A helpful, grounded answer.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.comment = crew_output_text(execute_crew_with_retry(crew))
        return self.state.comment

    @listen(or_(bug_crew, feature_crew, answer_crew))
    def post_reply(self) -> dict[str, str]:
        return {"label": self.state.label, "comment": self.state.comment}


@app.post("/agent7")
def bug_triage(request: BugRequest) -> dict[str, Any]:
    inputs = request.model_dump(mode="json", exclude_none=True)
    result = BugFlow().kickoff(inputs=inputs)
    if isinstance(result, BaseModel):
        result = result.model_dump(mode="json")
    artifact_path = save_artifact(7, "bug_triage", str(result))
    return {"project": 7, "result": {**result, "artifact": artifact_path}}


# ---------------------------------------------------------------------------
# Project 8 - Content Repurposing Flow (load article -> key points -> concurrent formats)
# ---------------------------------------------------------------------------

class RepurposeFlowState(BaseModel):
    article_url: str = ""
    article_text: str = ""
    key_points: str = ""
    linkedin: str = ""
    twitter: str = ""
    newsletter: str = ""


class RepurposeFlow(Flow[RepurposeFlowState]):
    @start()
    def load_article(self) -> str:
        if self.state.article_text:
            return self.state.article_text
        try:
            response = requests.get(
                self.state.article_url,
                timeout=20,
                headers={"User-Agent": "CrewAI content workflow/1.0"},
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to fetch article_url: {exc}",
            ) from exc
        soup = BeautifulSoup(response.text, "html.parser")
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()
        article = soup.find("article") or soup.body or soup
        self.state.article_text = article.get_text("\n", strip=True)[:50_000]
        if not self.state.article_text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No readable article text was found at article_url.",
            )
        return self.state.article_text

    @listen(load_article)
    def extract_points(self) -> str:
        llm = create_llm()
        self.state.key_points = prompt_llm(
            llm,
            f"Extract the central thesis and key facts as concise bullets. Do not add information.\n{self.state.article_text}",
        )
        return self.state.key_points

    @listen(extract_points)
    async def linkedin_crew(self) -> str:
        llm = create_llm()
        agent = Agent(
            role="LinkedIn Writer",
            goal="Write an engaging LinkedIn post around 150 words.",
            backstory="A thoughtful professional social writer.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=f"Create a LinkedIn post with a strong hook, about 150 words, from these points: {self.state.key_points}",
            expected_output="A LinkedIn post.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.linkedin = await asyncio.to_thread(lambda: crew_output_text(execute_crew_with_retry(crew)))
        return self.state.linkedin

    @listen(extract_points)
    async def twitter_crew(self) -> str:
        llm = create_llm()
        agent = Agent(
            role="Thread Writer",
            goal="Write a six-tweet thread.",
            backstory="A concise social media writer.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=f"Write exactly six numbered tweets from these points: {self.state.key_points}",
            expected_output="A six-tweet thread.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.twitter = await asyncio.to_thread(lambda: crew_output_text(execute_crew_with_retry(crew)))
        return self.state.twitter

    @listen(extract_points)
    async def newsletter_crew(self) -> str:
        llm = create_llm()
        agent = Agent(
            role="Newsletter Writer",
            goal="Write an intro and three useful bullets.",
            backstory="A clear newsletter editor.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=f"Write a short newsletter intro and exactly three bullets from these points: {self.state.key_points}",
            expected_output="A newsletter intro and three bullets.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.newsletter = await asyncio.to_thread(lambda: crew_output_text(execute_crew_with_retry(crew)))
        return self.state.newsletter

    @listen(and_(linkedin_crew, twitter_crew, newsletter_crew))
    def publish_pack(self) -> dict[str, str]:
        return {"linkedin": self.state.linkedin, "twitter_thread": self.state.twitter, "newsletter": self.state.newsletter}


@app.post("/agent8")
async def content_repurposing(request: RepurposeRequest) -> dict[str, Any]:
    inputs = {"article_url": str(request.article_url) if request.article_url else "", "article_text": request.article_text or ""}
    result = await RepurposeFlow().kickoff_async(inputs=inputs)
    if isinstance(result, BaseModel):
        result = result.model_dump(mode="json")
    artifact_path = save_artifact(8, "content_repurposing", str(result))
    return {"project": 8, "result": {**result, "artifact": artifact_path}}


# ---------------------------------------------------------------------------
# Project 9 - Lead Qualification Flow (scrape profile -> score -> route)
# ---------------------------------------------------------------------------

class LeadFlowState(BaseModel):
    name: str = ""
    website: str = ""
    profile: str = ""
    score: str = ""
    action: str = ""
    email_draft: str = ""


class LeadFlow(Flow[LeadFlowState]):
    @start()
    def capture_lead(self) -> str:
        return f"{self.state.name}: {self.state.website}"

    @listen(capture_lead)
    def enrich_crew(self) -> str:
        llm = create_llm()
        agent = Agent(
            role="Lead Researcher",
            goal="Build a concise lead profile from the public website.",
            backstory="A careful business researcher.",
            llm=llm,
            tools=[ScrapeWebsiteTool(website_url=self.state.website)],
            verbose=False,
        )
        task = Task(
            description=f"Review the website and summarize the organization, product, audience, and likely needs. Lead: {self.state.name}. Website: {self.state.website}",
            expected_output="A concise evidence-based lead profile.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.profile = crew_output_text(execute_crew_with_retry(crew))
        return self.state.profile

    @router(enrich_crew)
    def score_lead(self) -> str:
        llm = create_llm()
        result = prompt_llm(
            llm,
            f"Classify this lead as hot, warm, or cold based on likely fit and buying intent. Return only one word.\nName: {self.state.name}\nProfile: {self.state.profile}",
        ).lower()
        self.state.score = next((kind for kind in ("hot", "warm", "cold") if kind in result), "warm")
        return self.state.score

    @listen("hot")
    def outreach_crew(self) -> str:
        self.state.action = "outreach"
        llm = create_llm()
        agent = Agent(
            role="Outreach Writer",
            goal="Draft a relevant personal introduction email.",
            backstory="A respectful B2B communicator.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=f"Draft a concise personal email to {self.state.name} based only on this profile. Avoid unsupported personalization: {self.state.profile}",
            expected_output="A personal outreach email.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.email_draft = crew_output_text(execute_crew_with_retry(crew))
        return self.state.email_draft

    @listen("warm")
    def add_to_nurture(self) -> str:
        self.state.action = "nurture"
        return self.state.action

    @listen("cold")
    def archive_lead(self) -> str:
        self.state.action = "archive"
        return self.state.action

    @listen(or_(outreach_crew, add_to_nurture, archive_lead))
    def log_lead(self) -> dict[str, str]:
        return {"score": self.state.score, "action": self.state.action, "profile": self.state.profile, "email_draft": self.state.email_draft}


@app.post("/agent9")
def lead_qualification(request: LeadRequest) -> dict[str, Any]:
    result = LeadFlow().kickoff(inputs={"name": request.name, "website": str(request.website)})
    if isinstance(result, BaseModel):
        result = result.model_dump(mode="json")
    artifact_path = save_artifact(9, "lead_qualification", str(result))
    return {"project": 9, "result": {**result, "artifact": artifact_path}}


# ---------------------------------------------------------------------------
# Project 10 - Approval Report Flow (research/write -> await approval -> revise/publish)
# ---------------------------------------------------------------------------

class ApprovalFlowState(BaseModel):
    topic: str = ""
    audience: str = ""
    draft: str = ""
    decision: str = ""
    feedback: str = ""
    stage: str = ""
    final_report: str = ""


class ApprovalFlow(Flow[ApprovalFlowState]):
    @start()
    def collect_topic(self) -> str:
        return self.state.topic

    @router(collect_topic)
    def route_stage(self) -> str:
        if not self.state.draft:
            self.state.stage = "new"
        else:
            self.state.stage = self.state.decision or "new"
        return self.state.stage

    @listen("new")
    def research_and_write(self) -> str:
        llm = create_llm()
        researcher_one = Agent(role="Researcher One", goal="Find core facts and context", backstory="A careful researcher.", llm=llm, tools=[WebSearchTool()], verbose=False)
        researcher_two = Agent(role="Researcher Two", goal="Find relevant counterpoints", backstory="An evidence-focused researcher.", llm=llm, tools=[WebSearchTool()], verbose=False)
        researcher_three = Agent(role="Researcher Three", goal="Find audience-relevant examples", backstory="A practical researcher.", llm=llm, tools=[WebSearchTool()], verbose=False)
        research_tasks = [
            Task(description=f"Research the topic for {self.state.audience}: {self.state.topic}", expected_output="Core facts and sources.", agent=researcher_one),
            Task(description=f"Find important caveats and counterpoints for: {self.state.topic}", expected_output="Caveats and counterpoints.", agent=researcher_two),
            Task(description=f"Find relevant examples for audience {self.state.audience} on: {self.state.topic}", expected_output="Relevant examples.", agent=researcher_three),
        ]
        research = crew_output_text(execute_crew_with_retry(Crew(agents=[researcher_one, researcher_two, researcher_three], tasks=research_tasks, process=Process.sequential, verbose=False)))

        writer = Agent(role="Report Writer", goal="Write a well-supported report for the target audience.", backstory="A clear, accurate report writer.", llm=llm, verbose=False)
        write_task = Task(
            description=f"Write a polished report about {self.state.topic} for {self.state.audience}, using this research: {research}",
            expected_output="A Markdown report draft.",
            agent=writer,
        )
        self.state.draft = crew_output_text(execute_crew_with_retry(Crew(agents=[writer], tasks=[write_task], process=Process.sequential, verbose=False)))
        self.state.stage = "awaiting_review"
        return self.state.draft

    @listen("revise")
    def revision_crew(self) -> str:
        llm = create_llm()
        agent = Agent(
            role="Revision Editor",
            goal="Revise the report according to the feedback while preserving factual accuracy.",
            backstory="An attentive editor.",
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=f"Revise this draft for {self.state.audience}. Apply the feedback and return the full revised report.\nFEEDBACK: {self.state.feedback}\nDRAFT: {self.state.draft}",
            expected_output="A complete revised Markdown report.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        self.state.draft = crew_output_text(execute_crew_with_retry(crew))
        self.state.stage = "awaiting_review"
        return self.state.draft

    @listen("approved")
    def publish_final_report(self) -> str:
        self.state.final_report = self.state.draft
        self.state.stage = "published"
        return self.state.final_report

    @listen(or_(research_and_write, revision_crew, publish_final_report))
    def return_report(self) -> dict[str, str]:
        result = {"status": self.state.stage}
        key = "final_report" if self.state.stage == "published" else "draft"
        result[key] = self.state.final_report if self.state.stage == "published" else self.state.draft
        return result


@app.post("/agent10")
def approval_report(request: ApprovalRequest) -> dict[str, Any]:
    result = ApprovalFlow().kickoff(
        inputs={
            "topic": request.topic,
            "audience": request.audience,
            "draft": request.draft or "",
            "decision": request.decision or "",
            "feedback": request.feedback or "",
        }
    )
    if isinstance(result, BaseModel):
        result = result.model_dump(mode="json")
    artifact_path = save_artifact(10, "approval_report", str(result))
    return {"project": 10, "result": {**result, "artifact": artifact_path}}


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
