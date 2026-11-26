
from __future__ import annotations

from typing import Any, Dict, List, Optional
from urllib.parse import quote
import concurrent.futures
import os
import re
import time
import xml.etree.ElementTree as ET

import requests
from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.tools import BaseTool
from crewai_tools import ScrapeWebsiteTool

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

load_dotenv()

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

NVIDIA_API_KEY = os.getenv("NVIDIA_NIM_API_KEY") or os.getenv("NVIDIA_API_KEY")
S2_API_KEY = os.getenv("S2_API_KEY", "").strip()
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()

if not NVIDIA_API_KEY:
    raise EnvironmentError(
        "NVIDIA API key is missing. Add NVIDIA_NIM_API_KEY=your_key "
        "to the project's .env file."
    )

# ---------------------------------------------------------------------------
# NVIDIA NIM LLM CONFIGURATION
# ---------------------------------------------------------------------------

# Nemotron 3.5 Lightning
# Disable thinking to ensure final text is returned.
# Non-streaming mode avoids streaming response parsing issues.


# NVIDIA Nemotron 3.5 Lightning
llm = LLM(
    model="nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b",
    api_key=NVIDIA_API_KEY,
    max_tokens=4096,
    temperature=0.1,
    timeout=120,
    stream=False,
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    },
)

# ---------------------------------------------------------------------------
# Shared HTTP helper
# ---------------------------------------------------------------------------

SESSION = requests.Session()

SESSION.headers.update({
    "User-Agent": "MultiAgentResearchAssistant/1.0 (academic research tool)"
})


def safe_get(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    timeout: int = 25,
    retries: int = 2,
) -> Optional[requests.Response]:

    for attempt in range(retries + 1):

        try:
            response = SESSION.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
            )

            if response.status_code == 429 or response.status_code >= 500:

                if attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue

            response.raise_for_status()
            return response

        except requests.RequestException as exc:

            print(
                f"[HTTP] {url} attempt "
                f"{attempt + 1}/{retries + 1}: {exc}"
            )

            if attempt < retries:
                time.sleep(2 * (attempt + 1))

    return None


# ---------------------------------------------------------------------------
# Paper normalization and relevance
# ---------------------------------------------------------------------------

STOPWORDS = {
    "the", "a", "an", "of", "for", "in", "on", "with", "using",
    "based", "and", "or", "to", "is", "are", "system", "systems",
    "2020", "2021", "2022", "2023", "2024", "2025", "2026",
}


def query_terms(query: str) -> List[str]:

    return [
        word.lower()
        for word in re.split(r"\W+", query or "")
        if len(word) > 2 and word.lower() not in STOPWORDS
    ]


def is_relevant(paper: Dict[str, Any], query: str) -> bool:

    terms = query_terms(query)

    if not terms:
        return True

    title = str(paper.get("title") or "").lower()
    abstract = str(paper.get("abstract") or "").lower()

    title_matches = sum(term in title for term in terms)
    abstract_matches = sum(term in abstract for term in terms)

    if len(terms) == 1:
        return title_matches >= 1 or abstract_matches >= 1

    return (
        title_matches >= 1
        or abstract_matches >= max(2, (len(terms) + 1) // 2)
    )


def parse_abstract_fields(
    abstract: str,
    title: str,
) -> Dict[str, str]:

    abstract = (abstract or "").strip()

    sentences = (
        re.split(r"(?<=[.!?])\s+", abstract)
        if abstract else []
    )

    contribution = (
        " ".join(sentences[:2])
        if sentences
        else "Abstract unavailable; consult the original paper."
    )

    metric_pattern = re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:%|accuracy|F1(?:-score)?|BLEU|ROUGE|"
        r"AUC|AUROC|ms|milliseconds|NDCG|MRR|recall|precision|perplexity)\b",
        re.IGNORECASE,
    )

    metric_sentences = [
        sentence
        for sentence in sentences
        if metric_pattern.search(sentence)
    ]

    key_finding = (
        metric_sentences[0]
        if metric_sentences
        else (
            sentences[-1]
            if sentences
            else "Not stated in the available abstract."
        )
    )

    metrics = "; ".join(metric_pattern.findall(abstract)[:5])

    if not metrics:
        metrics = "Not reported in the available abstract"

    github_match = re.search(
        r"https?://github\.com/[^\s)]+",
        abstract,
        re.IGNORECASE,
    )

    practical_use = (
        f"Code link mentioned in abstract: {github_match.group(0)}"
        if github_match
        else "Consult the paper for implementation details."
    )

    return {
        "technical_contribution": contribution,
        "key_finding": key_finding,
        "metrics": metrics,
        "practical_use": practical_use,
    }


def normalize_paper(
    title: str,
    authors: str,
    year: Any,
    url: str,
    abstract: str,
    database: str,
) -> Optional[Dict[str, str]]:

    title = re.sub(r"\s+", " ", str(title or "")).strip()
    url = str(url or "").strip()

    if not title or not url.startswith("http"):
        return None

    try:
        year_int = int(year)
    except (TypeError, ValueError):
        return None

    if year_int < 2020:
        return None

    fields = parse_abstract_fields(abstract, title)

    return {
        "title": title,
        "authors": str(authors or "Authors not listed"),
        "year": str(year_int),
        "url": url,
        "abstract": str(abstract or "")[:1200],
        "database": database,
        **fields,
    }


def format_paper_block(paper: Dict[str, str]) -> str:

    return (
        f"Title: {paper['title']}\n"
        f"Authors: {paper['authors']}\n"
        f"Year: {paper['year']}\n"
        f"Source: {paper['url']}\n"
        f"Database: {paper['database']}\n"
        f"Technical Contribution: {paper['technical_contribution']}\n"
        f"Key Finding: {paper['key_finding']}\n"
        f"Metrics: {paper['metrics']}\n"
        f"Practical Use: {paper['practical_use']}"
    )


# ---------------------------------------------------------------------------
# Academic source tools
# ---------------------------------------------------------------------------

class ArxivSearchTool(BaseTool):

    name: str = "arxiv_search"

    description: str = (
        "Search arXiv for recent academic papers. Input should be a short "
        "research query, for example: 'object detection CNN'."
    )

    def _run(self, query: str) -> List[Dict[str, str]]:

        url = "https://export.arxiv.org/api/query"

        response = safe_get(
            url,
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": 20,
                "sortBy": "relevance",
                "sortOrder": "descending",
            },
            timeout=30,
        )

        if response is None:
            return []

        try:
            root = ET.fromstring(response.content)

            ns = {
                "atom": "http://www.w3.org/2005/Atom"
            }

            papers = []

            for entry in root.findall("atom:entry", ns):

                title_el = entry.find("atom:title", ns)
                summary_el = entry.find("atom:summary", ns)
                published_el = entry.find("atom:published", ns)
                id_el = entry.find("atom:id", ns)

                if (
                    title_el is None
                    or published_el is None
                    or id_el is None
                ):
                    continue

                authors = []

                for author in entry.findall("atom:author", ns):

                    name_el = author.find("atom:name", ns)

                    if name_el is not None and name_el.text:
                        authors.append(name_el.text.strip())

                paper = normalize_paper(
                    title=title_el.text,
                    authors=", ".join(authors[:5]),
                    year=published_el.text[:4],
                    url=id_el.text,
                    abstract=(
                        summary_el.text
                        if summary_el is not None
                        else ""
                    ),
                    database="arXiv",
                )

                if paper and is_relevant(paper, query):
                    papers.append(paper)

            return papers

        except (ET.ParseError, ValueError, TypeError) as exc:

            print(f"[arXiv] Could not parse response: {exc}")
            return []


class OpenAlexSearchTool(BaseTool):

    name: str = "openalex_search"

    description: str = (
        "Search OpenAlex for open-access academic works from 2020 onward. "
        "Input a concise research query."
    )

    def _run(self, query: str) -> List[Dict[str, str]]:

        response = safe_get(
            "https://api.openalex.org/works",
            params={
                "search": query,
                "filter": "publication_year:2020-2026,is_oa:true",
                "per_page": 20,
                "sort": "relevance_score:desc",
                "select": (
                    "title,authorships,publication_year,doi,"
                    "abstract_inverted_index,primary_location"
                ),
            },
            timeout=30,
        )

        if response is None:
            return []

        try:
            results = response.json().get("results", [])
            papers = []

            for item in results:

                year = item.get("publication_year")
                doi = item.get("doi") or ""

                url = (
                    doi
                    if doi.startswith("http")
                    else f"https://doi.org/{doi}" if doi
                    else ""
                )

                if not url:

                    location = item.get("primary_location") or {}

                    url = (
                        location.get("landing_page_url")
                        or location.get("pdf_url")
                        or ""
                    )

                inverted = item.get("abstract_inverted_index") or {}

                words = {
                    position: word
                    for word, positions in inverted.items()
                    for position in positions
                }

                abstract = " ".join(
                    words[pos] for pos in sorted(words)
                )[:1200]

                authorships = item.get("authorships") or []

                authors = ", ".join(
                    entry.get("author", {}).get("display_name", "")
                    for entry in authorships[:5]
                )

                paper = normalize_paper(
                    title=item.get("title"),
                    authors=authors,
                    year=year,
                    url=url,
                    abstract=abstract,
                    database="OpenAlex",
                )

                if paper and is_relevant(paper, query):
                    papers.append(paper)

            return papers

        except (ValueError, TypeError, KeyError) as exc:

            print(f"[OpenAlex] Could not parse response: {exc}")
            return []


class DoajSearchTool(BaseTool):

    name: str = "doaj_search"

    description: str = (
        "Search DOAJ open-access journals as a backup source. "
        "Input a concise research query."
    )

    def _run(self, query: str) -> List[Dict[str, str]]:

        response = safe_get(
            f"https://doaj.org/api/search/articles/{quote(query)}",
            params={
                "pageSize": 15,
                "sort": "created_date:desc",
            },
            timeout=35,
        )

        if response is None:
            return []

        try:
            papers = []

            for item in response.json().get("results", []):

                bib = item.get("bibjson") or {}

                identifiers = bib.get("identifier") or []

                doi = next(
                    (
                        entry.get("id")
                        for entry in identifiers
                        if (
                            entry.get("type") == "doi"
                            and entry.get("id")
                        )
                    ),
                    "",
                )

                links = bib.get("link") or []

                url = (
                    f"https://doi.org/{doi}"
                    if doi
                    else (
                        links[0].get("url", "")
                        if links else ""
                    )
                )

                authors = ", ".join(
                    entry.get("name", "")
                    for entry in (bib.get("author") or [])[:5]
                )

                paper = normalize_paper(
                    title=bib.get("title"),
                    authors=authors,
                    year=bib.get("year"),
                    url=url,
                    abstract=bib.get("abstract", ""),
                    database="DOAJ",
                )

                if paper and is_relevant(paper, query):
                    papers.append(paper)

            return papers

        except (ValueError, TypeError, KeyError) as exc:

            print(f"[DOAJ] Could not parse response: {exc}")
            return []


class SemanticScholarSearchTool(BaseTool):

    name: str = "semantic_scholar_search"

    description: str = (
        "Search Semantic Scholar for recent papers. This tool requires "
        "S2_API_KEY in the .env file."
    )

    def _run(self, query: str) -> List[Dict[str, str]]:

        if not S2_API_KEY:
            print("[Semantic Scholar] S2_API_KEY not set; skipping.")
            return []

        response = safe_get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={
                "query": query,
                "limit": 15,
                "fields": (
                    "title,authors,year,abstract,"
                    "openAccessPdf,paperId"
                ),
            },
            headers={
                "x-api-key": S2_API_KEY
            },
            timeout=30,
        )

        if response is None:
            return []

        try:
            papers = []

            for item in response.json().get("data", []):

                pdf = item.get("openAccessPdf") or {}

                url = (
                    pdf.get("url")
                    or (
                        f"https://www.semanticscholar.org/paper/"
                        f"{item.get('paperId')}"
                        if item.get("paperId")
                        else ""
                    )
                )

                authors = ", ".join(
                    author.get("name", "")
                    for author in (item.get("authors") or [])[:5]
                )

                paper = normalize_paper(
                    title=item.get("title"),
                    authors=authors,
                    year=item.get("year"),
                    url=url,
                    abstract=item.get("abstract", ""),
                    database="Semantic Scholar",
                )

                if paper and is_relevant(paper, query):
                    papers.append(paper)

            return papers

        except (ValueError, TypeError, KeyError) as exc:

            print(f"[Semantic Scholar] Could not parse response: {exc}")
            return []


# ---------------------------------------------------------------------------
# Multi-source search tool
# ---------------------------------------------------------------------------

class MultiSourceSearchTool(BaseTool):

    name: str = "multi_source_search"

    description: str = (
        "Search for real academic papers. Searches arXiv and OpenAlex, "
        "optionally Semantic Scholar, then DOAJ if fewer than five papers "
        "were found. Input a short query of about 2-5 words."
    )

    def _run(self, query: str) -> str:

        query = (query or "").strip()

        if not query:
            return "NO_PAPERS_FOUND: query was empty."

        source_tools = [
            ("arXiv", ArxivSearchTool()),
            ("OpenAlex", OpenAlexSearchTool()),
        ]

        if S2_API_KEY:

            source_tools.append(
                (
                    "Semantic Scholar",
                    SemanticScholarSearchTool(),
                )
            )

        all_papers: List[Dict[str, str]] = []
        source_counts: Dict[str, int] = {}

        # Run primary sources concurrently.
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(source_tools)
        ) as executor:

            future_map = {
                executor.submit(tool._run, query): source
                for source, tool in source_tools
            }

            for future in concurrent.futures.as_completed(future_map):

                source = future_map[future]

                try:
                    found = future.result()
                    source_counts[source] = len(found)
                    all_papers.extend(found)

                except Exception as exc:

                    source_counts[source] = 0
                    print(f"[{source}] Search failed: {exc}")

        # DOAJ is the backup if primary sources return fewer than five.
        if len(all_papers) < 5:

            try:
                backup = DoajSearchTool()._run(query)

                source_counts["DOAJ"] = len(backup)
                all_papers.extend(backup)

            except Exception as exc:

                source_counts["DOAJ"] = 0
                print(f"[DOAJ] Backup search failed: {exc}")

        else:
            source_counts["DOAJ"] = 0

        # Deduplicate by normalized title.
        unique: List[Dict[str, str]] = []
        seen = set()

        for paper in all_papers:

            key = re.sub(
                r"\W+",
                "",
                paper["title"].lower(),
            )

            if key and key not in seen:
                seen.add(key)
                unique.append(paper)

        unique.sort(
            key=lambda paper: (
                int(paper["year"]),
                paper["database"] in (
                    "arXiv",
                    "Semantic Scholar",
                ),
            ),
            reverse=True,
        )

        if not unique:

            counts = ", ".join(
                f"{name}={count}"
                for name, count in source_counts.items()
            )

            return (
                f"NO_PAPERS_FOUND for query '{query}'. "
                f"Source results: {counts}. "
                "Try a broader or shorter query."
            )

        blocks = [
            format_paper_block(paper)
            for paper in unique[:10]
        ]

        counts = ", ".join(
            f"{name}={count}"
            for name, count in source_counts.items()
        )

        return (
            f"FOUND {len(unique)} academic papers. "
            f"Source counts: {counts}\n"
            "The following records were retrieved from academic APIs. "
            "Use only these records; do not invent paper titles, authors, "
            "URLs, years, results, or metrics.\n\n"
            + "\n\n---\n\n".join(blocks)
        )


# ---------------------------------------------------------------------------
# Tool instances
# ---------------------------------------------------------------------------

multi_source_search = MultiSourceSearchTool()
arxiv_tool = ArxivSearchTool()
openalex_tool = OpenAlexSearchTool()
doaj_tool = DoajSearchTool()
semantic_scholar_tool = SemanticScholarSearchTool()

research_tools = [
    multi_source_search,
    arxiv_tool,
    openalex_tool,
    doaj_tool,
    semantic_scholar_tool,
]

# Serper is optional.
if SERPER_API_KEY:

    from crewai_tools import SerperDevTool

    research_tools.append(
        SerperDevTool(
            api_key=SERPER_API_KEY,
            name="web_search",
            description=(
                "Last-resort web search only when academic database "
                "searches return no papers. Prefer academic publisher "
                "and preprint pages."
            ),
        )
    )

# Scraping is optional.
try:

    web_scrape = ScrapeWebsiteTool()
    research_tools.append(web_scrape)

except Exception as exc:

    print(
        f"[Tools] Website scraper could not be initialized: {exc}"
    )


# ---------------------------------------------------------------------------
# Research validation
# ---------------------------------------------------------------------------

def validate_research(result: Any):

    raw = getattr(result, "raw", "") or ""
    text = raw.strip()

    if not text:

        return (
            False,
            "Research output is empty. Search academic sources again.",
        )

    if "NO_PAPERS_FOUND" in text.upper():

        return (
            False,
            "No academic papers were retrieved. "
            "Do not write a report from general knowledge. "
            "Try a broader 2-4 word academic search query.",
        )

    title_count = len(
        re.findall(
            r"(?im)^\s*Title\s*:",
            text,
        )
    )

    url_count = len(
        re.findall(
            r"https?://\S+",
            text,
        )
    )

    if title_count == 0 or url_count == 0:

        return (
            False,
            "The research result does not contain traceable paper "
            "titles and source URLs. Search academic databases and "
            "return the source records directly. Do not invent references.",
        )

    return True, text


# ---------------------------------------------------------------------------
# Crew definition
# ---------------------------------------------------------------------------

@CrewBase
class ResearchAssistantCrew:

    agents: List[BaseAgent]
    tasks: List[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def planner_agent(self) -> Agent:

        return Agent(
            config=self.agents_config["planner_agent"],
            llm=llm,
            verbose=True,
            max_iter=2,
            respect_context_window=True,
        )

    @agent
    def researcher_agent(self) -> Agent:

        return Agent(
            config=self.agents_config["researcher_agent"],
            llm=llm,
            tools=research_tools,
            verbose=True,
            max_iter=7,
            respect_context_window=True,
        )

    @agent
    def writer_agent(self) -> Agent:

        return Agent(
            config=self.agents_config["writer_agent"],
            llm=llm,
            verbose=True,
            max_iter=2,
            respect_context_window=True,
        )

    @agent
    def review_agent(self) -> Agent:

        return Agent(
            config=self.agents_config["review_agent"],
            llm=llm,
            verbose=True,
            max_iter=1,
            respect_context_window=True,
        )

    @task
    def planning_task(self) -> Task:

        return Task(
            config=self.tasks_config["planning_task"],
        )

    @task
    def research_task(self) -> Task:

        return Task(
            config=self.tasks_config["research_task"],
            context=[self.planning_task()],
            guardrail=validate_research,
            guardrail_max_retries=1,
        )

    @task
    def writing_task(self) -> Task:

        return Task(
            config=self.tasks_config["writing_task"],
            context=[self.research_task()],
        )

    @task
    def review_task(self) -> Task:

        return Task(
            config=self.tasks_config["review_task"],
            context=[self.writing_task()],
            output_file="final_report.md",
        )

    @crew
    def crew(self) -> Crew:

        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            max_rpm=10,
        )
