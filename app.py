import asyncio
import os
import re
from io import StringIO
from typing import Any, Literal

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"

import pandas as pd
import requests
from bs4 import BeautifulSoup
from crewai import Agent, Crew, LLM, Process, Task
from crewai.flow.flow import Flow, and_, listen, or_, router, start
from crewai.tools import BaseTool
from crewai_tools import ScrapeWebsiteTool
from duckduckgo_search import DDGS
from fastapi import FastAPI, HTTPException
from pydantic import AnyHttpUrl, BaseModel, Field, model_validator


app = FastAPI(title="CREWAI Project API", version="1.0.0")


class SearchTool(BaseTool):
	name: str = "DuckDuckGo web search"
	description: str = "Search the public web and return concise result snippets."

	def _run(self, query: str) -> str:
		try:
			with DDGS() as search:
				results = list(search.text(query, max_results=5))
			return "\n".join(
				f"{item.get('title', '')}: {item.get('body', '')} ({item.get('href', '')})"
				for item in results
			) or "No search results found."
		except Exception as exc:
			raise RuntimeError("DuckDuckGo search failed.") from exc


class SalesStats(BaseModel):
	rows: int
	columns: list[str]
	numeric_summary: dict[str, dict[str, float]]


class BlogRequest(BaseModel):
	topic: str = Field(min_length=3, max_length=500)


class CompetitorRequest(BaseModel):
	competitor_urls: list[AnyHttpUrl] = Field(min_length=1, max_length=3)


class MeetingRequest(BaseModel):
	transcript: str = Field(min_length=20, max_length=100_000)


class DataReportRequest(BaseModel):
	csv_text: str = Field(min_length=5, max_length=1_000_000)


class SupportRequest(BaseModel):
	ticket: str = Field(min_length=5, max_length=20_000)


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
	def require_article_source(self) -> "RepurposeRequest":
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
	def validate_review_call(self) -> "ApprovalRequest":
		if self.draft and not self.decision:
			raise ValueError("decision is required when a draft is provided.")
		if self.decision == "revise" and not self.feedback:
			raise ValueError("feedback is required when decision is revise.")
		return self


def get_llm() -> LLM:
	api_key = os.getenv("GEMINI_API_KEY")
	if not api_key:
		raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured.")
	return LLM(model="gemini/gemini-2.0-flash", api_key=api_key)


def run_crew(agents: list[Agent], tasks: list[Task], llm: LLM, process: Process = Process.sequential) -> Any:
	crew_options: dict[str, Any] = {
		"agents": agents,
		"tasks": tasks,
		"process": process,
		"verbose": False,
	}
	if process == Process.hierarchical:
		crew_options["manager_llm"] = llm
	return Crew(**crew_options).kickoff()


def output_text(result: Any) -> str:
	if isinstance(result, str):
		return result
	raw = getattr(result, "raw", None)
	return str(raw if raw is not None else result)


def make_agent(role: str, goal: str, backstory: str, llm: LLM, tools: list[Any] | None = None) -> Agent:
	return Agent(
		role=role,
		goal=goal,
		backstory=backstory,
		llm=llm,
		tools=tools or [],
		verbose=False,
	)


def make_task(description: str, expected_output: str, agent: Agent, **kwargs: Any) -> Task:
	return Task(description=description, expected_output=expected_output, agent=agent, **kwargs)


def call_llm(llm: LLM, prompt: str) -> str:
	response = llm.call([{"role": "user", "content": prompt}])
	return str(response)


def safe_response(operation: Any) -> Any:
	try:
		result = operation()
		if isinstance(result, BaseModel):
			return result.model_dump(mode="json")
		return result
	except HTTPException:
		raise
	except Exception as exc:
		raise HTTPException(status_code=502, detail="The agent workflow failed to complete.") from exc


async def safe_response_async(operation: Any) -> Any:
	try:
		result = await operation()
		if isinstance(result, BaseModel):
			return result.model_dump(mode="json")
		return result
	except HTTPException:
		raise
	except Exception as exc:
		raise HTTPException(status_code=502, detail="The agent workflow failed to complete.") from exc


def one_agent_crew(
	llm: LLM,
	role: str,
	goal: str,
	backstory: str,
	task_description: str,
	expected_output: str,
	tools: list[Any] | None = None,
) -> str:
	agent = make_agent(role, goal, backstory, llm, tools)
	task = make_task(task_description, expected_output, agent)
	return output_text(run_crew([agent], [task], llm))


@app.get("/")
def root() -> dict[str, str]:
	return safe_response(lambda: {"service": "CREWAI Project API", "docs": "/docs", "health": "/health"})


@app.get("/health")
def health() -> dict[str, str]:
	return safe_response(lambda: {"status": "ok"})


# Sequential research, drafting, and editing for a Markdown blog post.
@app.post("/agent/1")
def blog_post(request: BlogRequest) -> dict[str, str]:
	def execute() -> dict[str, str]:
		llm = get_llm()
		researcher = make_agent(
			"Researcher", "Find accurate, current information", "A careful web researcher.", llm, [SearchTool()]
		)
		writer = make_agent("Writer", "Write a useful 600-word blog draft", "A clear, engaging blog writer.", llm)
		editor = make_agent("Editor", "Improve tone and verify factual consistency", "A precise editor.", llm)
		tasks = [
			make_task(f"Research this topic and return useful sourced facts: {request.topic}", "A concise research brief.", researcher),
			make_task(f"Write an approximately 600-word blog post about {request.topic} from the research.", "A blog draft in Markdown.", writer),
			make_task("Edit the draft for clarity, consistent tone, and unsupported claims. Return only the final post.", "The finished Markdown blog post.", editor),
		]
		return {"blog_post": output_text(run_crew([researcher, writer, editor], tasks, llm))}

	return safe_response(execute)


# Hierarchical competitor research with site scraping, pricing, news, and SWOT synthesis.
@app.post("/agent/2")
def competitor_analysis(request: CompetitorRequest) -> dict[str, str]:
	def execute() -> dict[str, str]:
		llm = get_llm()
		scraper = make_agent(
			"Site Scraper", "Extract useful public company information", "A diligent website analyst.", llm,
			[ScrapeWebsiteTool(website_url=str(url)) for url in request.competitor_urls],
		)
		pricing = make_agent("Pricing Analyst", "Compare public pricing and packaging", "A commercial analyst.", llm)
		news = make_agent("News Analyst", "Find recent competitor developments", "A concise market researcher.", llm, [SearchTool()])
		strategist = make_agent("Strategist", "Synthesize findings into a SWOT comparison", "A pragmatic strategy consultant.", llm)
		urls = ", ".join(str(url) for url in request.competitor_urls)
		tasks = [
			make_task(f"Review these competitor sites and report product, audience, and positioning: {urls}", "Comparable site notes.", scraper),
			make_task(f"Analyze pricing and packaging for: {urls}. Note uncertainty where pricing is unavailable.", "A pricing comparison.", pricing),
			make_task(f"Search for recent news about these companies: {urls}", "A sourced news summary.", news),
			make_task("Create a concise Markdown report with competitor summaries and a comparative SWOT table.", "A Markdown competitor analysis.", strategist),
		]
		report = output_text(run_crew([scraper, pricing, news, strategist], tasks, llm, Process.hierarchical))
		return {"report": report}

	return safe_response(execute)


# Parallel meeting summary, action, and decision tasks joined by a formatter.
@app.post("/agent/3")
def meeting_notes(request: MeetingRequest) -> dict[str, str]:
	def execute() -> dict[str, str]:
		llm = get_llm()
		summarizer = make_agent("Summarizer", "Summarize meetings in five lines", "A concise note-taker.", llm)
		action_finder = make_agent("Action Finder", "Identify actions, owners, and due dates", "A detail-focused coordinator.", llm)
		decision_logger = make_agent("Decision Logger", "Record explicit decisions", "A precise meeting secretary.", llm)
		formatter = make_agent("Formatter", "Assemble readable meeting notes", "An organized editor.", llm)
		transcript = request.transcript
		summary_task = make_task(f"Summarize in exactly five lines:\n{transcript}", "Five-line summary.", summarizer, async_execution=True)
		action_task = make_task(f"Extract each action with owner and due date; mark unknown details as unspecified:\n{transcript}", "Action list with owners and due dates.", action_finder, async_execution=True)
		decision_task = make_task(f"List decisions explicitly made. Do not invent decisions:\n{transcript}", "Decision log.", decision_logger, async_execution=True)
		format_task = make_task("Combine the three preceding results into polished Markdown with Summary, Actions, and Decisions headings.", "Complete meeting notes in Markdown.", formatter, context=[summary_task, action_task, decision_task])
		result = run_crew([summarizer, action_finder, decision_logger, formatter], [summary_task, action_task, decision_task, format_task], llm)
		return {"meeting_notes": output_text(result)}

	return safe_response(execute)


# Pandas-backed structured statistics followed by findings and a numeric review.
@app.post("/agent/4")
def data_report(request: DataReportRequest) -> dict[str, Any]:
	def execute() -> dict[str, Any]:
		try:
			frame = pd.read_csv(StringIO(request.csv_text))
		except Exception as exc:
			raise HTTPException(status_code=422, detail="csv_text must contain valid CSV data with a header row.") from exc
		if frame.empty or len(frame.columns) == 0:
			raise HTTPException(status_code=422, detail="CSV data must contain at least one row and one column.")
		numeric = frame.select_dtypes(include="number").describe().to_dict()
		stats = SalesStats(
			rows=int(len(frame)),
			columns=[str(column) for column in frame.columns],
			numeric_summary={
				str(column): {str(key): float(value) for key, value in values.items() if pd.notna(value)}
				for column, values in numeric.items()
			},
		)
		llm = get_llm()
		analyst = make_agent("Data Analyst", "Describe data statistics accurately", "A rigorous quantitative analyst.", llm)
		writer = make_agent("Insight Writer", "Select the three most useful findings", "A business-focused analyst.", llm)
		reviewer = make_agent("Reviewer", "Check each reported number against source statistics", "A skeptical data reviewer.", llm)
		data_context = stats.model_dump_json()
		stats_task = make_task(f"Analyze these pandas-computed CSV statistics and return the SalesStats structure only: {data_context}", "A SalesStats object.", analyst, output_pydantic=SalesStats)
		insight_task = make_task(f"Write the top three useful findings from these verified statistics: {data_context}", "Three concise findings.", writer)
		review_task = make_task("Review the findings for numerical accuracy against the supplied statistics and return a short Markdown report.", "A checked Markdown report with top three findings.", reviewer, context=[stats_task, insight_task])
		result = run_crew([analyst, writer, reviewer], [stats_task, insight_task, review_task], llm)
		return {"stats": stats.model_dump(mode="json"), "report": output_text(result)}

	return safe_response(execute)


class SupportState(BaseModel):
	ticket: str = ""
	category: str = ""
	priority: str = "normal"
	resolution: str = ""


class SupportFlow(Flow[SupportState]):
	@start()
	def receive_ticket(self) -> str:
		return self.state.ticket

	@listen(receive_ticket)
	def categorize_ticket(self) -> str:
		result = call_llm(get_llm(), f"Categorize this support ticket as billing, account_access, technical, feature, or other. Return only the category.\n\n{self.state.ticket}")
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
	def prioritize_access(self) -> str:
		self.state.priority = "high"
		return "account_access"

	@listen("other")
	def prioritize_other(self) -> str:
		self.state.priority = "normal"
		return "other"

	@listen(or_(prioritize_billing, prioritize_access, prioritize_other))
	def resolve_ticket(self) -> dict[str, str]:
		self.state.resolution = one_agent_crew(
			get_llm(), "Support Specialist", "Resolve the customer's ticket clearly and safely.", "A helpful support specialist.",
			f"Write a concise resolution for this {self.state.category} ticket (priority: {self.state.priority}): {self.state.ticket}",
			"A customer-ready resolution.",
		)
		return {"category": self.state.category, "priority": self.state.priority, "resolution": self.state.resolution}


# Routes support tickets by category and assigns high priority to billing and access.
@app.post("/agent/5")
def customer_support(request: SupportRequest) -> Any:
	return safe_response(lambda: SupportFlow().kickoff(inputs={"ticket": request.ticket}))


class ResumeState(BaseModel):
	resume_text: str = ""
	job_description: str = ""
	score: int = 0
	decision: str = ""
	summary: str = ""
	rejection_email: str = ""


class ResumeFlow(Flow[ResumeState]):
	@start()
	def load_resumes(self) -> str:
		return self.state.resume_text

	@listen(load_resumes)
	def score_resume(self) -> int:
		response = call_llm(get_llm(), f"Score the resume's fit to the job description from 0 to 10. Return exactly one integer.\nJOB:\n{self.state.job_description}\nRESUME:\n{self.state.resume_text}")
		match = re.search(r"\b(10|[0-9])\b", response)
		if not match:
			raise ValueError("The resume scorer did not return a valid score.")
		self.state.score = int(match.group(1))
		return self.state.score

	@router(score_resume)
	def check_score(self) -> str:
		self.state.decision = "shortlist" if self.state.score >= 7 else "reject"
		return self.state.decision

	@listen("shortlist")
	def summarize_candidate(self) -> str:
		self.state.summary = one_agent_crew(
			get_llm(), "Recruiting Analyst", "Summarize candidate strengths and gaps against the role.", "A fair, evidence-based recruiter.",
			f"Summarize strengths and gaps for this resume against the job description.\nJOB: {self.state.job_description}\nRESUME: {self.state.resume_text}",
			"A concise strengths-and-gaps summary.",
		)
		return self.state.summary

	@listen("reject")
	def draft_rejection(self) -> str:
		self.state.rejection_email = one_agent_crew(
			get_llm(), "Recruiter", "Draft a kind, professional rejection email.", "A considerate recruiting communicator.",
			"Write a brief, polite rejection email for an applicant. Do not make claims about the candidate that were not provided.",
			"A ready-to-send rejection email.",
		)
		return self.state.rejection_email

	@listen(or_(summarize_candidate, draft_rejection))
	def save_results(self) -> dict[str, Any]:
		response: dict[str, Any] = {"score": self.state.score, "decision": self.state.decision}
		response["summary" if self.state.decision == "shortlist" else "rejection_email"] = self.state.summary if self.state.decision == "shortlist" else self.state.rejection_email
		return response


# Scores a resume and routes it to a shortlist summary or rejection email.
@app.post("/agent/6")
def resume_screening(request: ResumeRequest) -> Any:
	return safe_response(lambda: ResumeFlow().kickoff(inputs=request.model_dump()))


class BugState(BaseModel):
	title: str = ""
	body: str = ""
	docs_url: str = ""
	issue_type: str = ""
	label: str = ""
	comment: str = ""


class BugFlow(Flow[BugState]):
	@start()
	def read_issue(self) -> str:
		return f"{self.state.title}\n{self.state.body}"

	@listen(read_issue)
	def classify_issue(self) -> str:
		result = call_llm(get_llm(), f"Classify this issue as bug, feature, or question. Return only one label.\n{self.state.title}\n{self.state.body}").lower()
		self.state.issue_type = next((kind for kind in ("bug", "feature", "question") if kind in result), "question")
		return self.state.issue_type

	@router(classify_issue)
	def route_type(self) -> str:
		return self.state.issue_type

	@listen("bug")
	def bug_crew(self) -> str:
		self.state.label = "bug"
		self.state.comment = one_agent_crew(
			get_llm(), "Bug Triage Analyst", "Assess severity and make reproduction steps actionable.", "An experienced software triager.",
			f"Assess severity and list reproduction steps based only on this report.\n{self.state.title}\n{self.state.body}", "Severity and reproduction steps.",
		)
		return self.state.comment

	@listen("feature")
	def feature_crew(self) -> str:
		self.state.label = "feature"
		self.state.comment = one_agent_crew(
			get_llm(), "Product Analyst", "Turn feature requests into clear user stories.", "A product analyst.",
			f"Write a concise user story and acceptance criteria for this request: {self.state.title}\n{self.state.body}", "User story and acceptance criteria.",
		)
		return self.state.comment

	@listen("question")
	def answer_crew(self) -> str:
		self.state.label = "question"
		tools = [ScrapeWebsiteTool(website_url=self.state.docs_url)] if self.state.docs_url else []
		self.state.comment = one_agent_crew(
			get_llm(), "Documentation Support", "Answer the issue using the supplied documentation when available.", "A careful technical support engineer.",
			f"Answer this question. Use the documentation tool if available and say when details are uncertain.\n{self.state.title}\n{self.state.body}\nDocs: {self.state.docs_url or 'not supplied'}",
			"A helpful, grounded answer.", tools,
		)
		return self.state.comment

	@listen(or_(bug_crew, feature_crew, answer_crew))
	def post_reply(self) -> dict[str, str]:
		return {"label": self.state.label, "comment": self.state.comment}


# Routes reported issues to bug, feature-request, or documentation-answer crews.
@app.post("/agent/7")
def bug_triage(request: BugRequest) -> Any:
	inputs = request.model_dump(mode="json", exclude_none=True)
	return safe_response(lambda: BugFlow().kickoff(inputs=inputs))


class RepurposeState(BaseModel):
	article_url: str = ""
	article_text: str = ""
	key_points: str = ""
	linkedin: str = ""
	twitter: str = ""
	newsletter: str = ""


class RepurposeFlow(Flow[RepurposeState]):
	@start()
	def load_article(self) -> str:
		if self.state.article_text:
			return self.state.article_text
		response = requests.get(self.state.article_url, timeout=20, headers={"User-Agent": "CREWAI content workflow/1.0"})
		response.raise_for_status()
		soup = BeautifulSoup(response.text, "html.parser")
		for element in soup(["script", "style", "nav", "footer", "header"]):
			element.decompose()
		article = soup.find("article") or soup.body or soup
		self.state.article_text = article.get_text("\n", strip=True)[:50_000]
		if not self.state.article_text:
			raise ValueError("No readable article text was found at article_url.")
		return self.state.article_text

	@listen(load_article)
	def extract_points(self) -> str:
		self.state.key_points = call_llm(get_llm(), f"Extract the central thesis and key facts as concise bullets. Do not add information.\n{self.state.article_text}")
		return self.state.key_points

	@listen(extract_points)
	async def linkedin_crew(self) -> str:
		self.state.linkedin = await asyncio.to_thread(
			one_agent_crew, get_llm(), "LinkedIn Writer", "Write an engaging LinkedIn post around 150 words.", "A thoughtful professional social writer.",
			f"Create a LinkedIn post with a strong hook, about 150 words, from these points: {self.state.key_points}", "A LinkedIn post.",
		)
		return self.state.linkedin

	@listen(extract_points)
	async def twitter_crew(self) -> str:
		self.state.twitter = await asyncio.to_thread(
			one_agent_crew, get_llm(), "Thread Writer", "Write a six-tweet thread.", "A concise social media writer.",
			f"Write exactly six numbered tweets from these points: {self.state.key_points}", "A six-tweet thread.",
		)
		return self.state.twitter

	@listen(extract_points)
	async def newsletter_crew(self) -> str:
		self.state.newsletter = await asyncio.to_thread(
			one_agent_crew, get_llm(), "Newsletter Writer", "Write an intro and three useful bullets.", "A clear newsletter editor.",
			f"Write a short newsletter intro and exactly three bullets from these points: {self.state.key_points}", "A newsletter intro and three bullets.",
		)
		return self.state.newsletter

	@listen(and_(linkedin_crew, twitter_crew, newsletter_crew))
	def publish_pack(self) -> dict[str, str]:
		return {"linkedin": self.state.linkedin, "twitter_thread": self.state.twitter, "newsletter": self.state.newsletter}


# Repurposes article content into three concurrently generated publishing formats.
@app.post("/agent/8")
async def content_repurposing(request: RepurposeRequest) -> Any:
	inputs = {"article_url": str(request.article_url) if request.article_url else "", "article_text": request.article_text or ""}
	return await safe_response_async(lambda: RepurposeFlow().kickoff_async(inputs=inputs))


class LeadState(BaseModel):
	name: str = ""
	website: str = ""
	profile: str = ""
	score: str = ""
	action: str = ""
	email_draft: str = ""


class LeadFlow(Flow[LeadState]):
	@start()
	def capture_lead(self) -> str:
		return f"{self.state.name}: {self.state.website}"

	@listen(capture_lead)
	def enrich_crew(self) -> str:
		self.state.profile = one_agent_crew(
			get_llm(), "Lead Researcher", "Build a concise lead profile from the public website.", "A careful business researcher.",
			f"Review the website and summarize the organization, product, audience, and likely needs. Lead: {self.state.name}. Website: {self.state.website}",
			"A concise evidence-based lead profile.", [ScrapeWebsiteTool(website_url=self.state.website)],
		)
		return self.state.profile

	@router(enrich_crew)
	def score_lead(self) -> str:
		result = call_llm(get_llm(), f"Classify this lead as hot, warm, or cold based on likely fit and buying intent. Return only one word.\nName: {self.state.name}\nProfile: {self.state.profile}").lower()
		self.state.score = next((kind for kind in ("hot", "warm", "cold") if kind in result), "warm")
		return self.state.score

	@listen("hot")
	def outreach_crew(self) -> str:
		self.state.action = "outreach"
		self.state.email_draft = one_agent_crew(
			get_llm(), "Outreach Writer", "Draft a relevant personal introduction email.", "A respectful B2B communicator.",
			f"Draft a concise personal email to {self.state.name} based only on this profile. Avoid unsupported personalization: {self.state.profile}", "A personal outreach email.",
		)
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


# Enriches a public lead profile and routes it to outreach, nurture, or archive.
@app.post("/agent/9")
def lead_qualification(request: LeadRequest) -> Any:
	return safe_response(lambda: LeadFlow().kickoff(inputs={"name": request.name, "website": str(request.website)}))


class ApprovalState(BaseModel):
	topic: str = ""
	audience: str = ""
	draft: str = ""
	decision: str = ""
	feedback: str = ""
	stage: str = ""
	final_report: str = ""


class ApprovalFlow(Flow[ApprovalState]):
	@start()
	def collect_topic(self) -> str:
		return self.state.topic

	@router(collect_topic)
	def route_stage(self) -> str:
		if not self.state.draft:
			self.state.stage = "new"
		else:
			self.state.stage = self.state.decision
		return self.state.stage

	@listen("new")
	def research_and_write(self) -> str:
		llm = get_llm()
		researcher_one = make_agent("Researcher One", "Find core facts and context", "A careful researcher.", llm, [SearchTool()])
		researcher_two = make_agent("Researcher Two", "Find relevant counterpoints", "An evidence-focused researcher.", llm, [SearchTool()])
		researcher_three = make_agent("Researcher Three", "Find audience-relevant examples", "A practical researcher.", llm, [SearchTool()])
		research_tasks = [
			make_task(f"Research the topic for {self.state.audience}: {self.state.topic}", "Core facts and sources.", researcher_one),
			make_task(f"Find important caveats and counterpoints for: {self.state.topic}", "Caveats and counterpoints.", researcher_two),
			make_task(f"Find relevant examples for audience {self.state.audience} on: {self.state.topic}", "Relevant examples.", researcher_three),
		]
		research = output_text(run_crew([researcher_one, researcher_two, researcher_three], research_tasks, llm))
		self.state.draft = one_agent_crew(
			llm, "Report Writer", "Write a well-supported report for the target audience.", "A clear, accurate report writer.",
			f"Write a polished report about {self.state.topic} for {self.state.audience}, using this research: {research}", "A Markdown report draft.",
		)
		self.state.stage = "awaiting_review"
		return self.state.draft

	@listen("revise")
	def revision_crew(self) -> str:
		self.state.draft = one_agent_crew(
			get_llm(), "Revision Editor", "Revise the report according to the feedback while preserving factual accuracy.", "An attentive editor.",
			f"Revise this draft for {self.state.audience}. Apply the feedback and return the full revised report.\nFEEDBACK: {self.state.feedback}\nDRAFT: {self.state.draft}",
			"A complete revised Markdown report.",
		)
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
		result["final_report" if self.state.stage == "published" else "draft"] = self.state.final_report if self.state.stage == "published" else self.state.draft
		return result


# Supports two-call research, revision, and explicit approval before publication.
@app.post("/agent/10")
def approval_report(request: ApprovalRequest) -> Any:
	inputs = request.model_dump(exclude_none=True)
	return safe_response(lambda: ApprovalFlow().kickoff(inputs=inputs))
