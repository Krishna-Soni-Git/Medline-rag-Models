from __future__ import annotations

import re
from typing import Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

load_dotenv()


class MedlinePlusTools:
    BASE_URL = "https://medlineplus.gov"
    SEARCH_URL = "https://vsearch.nlm.nih.gov/vivisimo/cgi-bin/query-meta"

    TOPIC_ALIASES = {
        "cholesterol": "cholesterol",
        "high cholesterol": "cholesterol",

        "hypertension": "highbloodpressure",
        "high blood pressure": "highbloodpressure",
        "hypotension": "lowbloodpressure",
        "low blood pressure": "lowbloodpressure",

        "hyperlipidemia": "cholesterol",

        "diabetes": "diabetes",
        "diabetes mellitus": "diabetes",
        "type 2 diabetes": "diabetestype2",
        "type 1 diabetes": "diabetestype1",

        "kidney disease": "kidneydiseases",
        "chronic kidney disease": "chronickidneydisease",

        "insomnia": "insomnia",
        "bipolar disorder": "bipolardisorder",
        "asthma": "asthma",
    }

    INTENT_NOISE = {
        "lower", "reduce", "prevent", "prevention", "naturally", "natural",
        "avoid", "stop", "help", "manage", "control", "risk", "risks",
        "diet", "exercise", "lifestyle",
    }

    TOP_K = 4
    RERANK_FETCH_K = 10

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (Educational Agentic RAG)"})
        self._cache: Dict[str, Dict] = {}

        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.cross_encoder = HuggingFaceCrossEncoder(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def _normalize_topic(self, text: str) -> str:
        t = (text or "").lower()
        t = re.sub(r"[?.,!]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()

        # Strip common intent words to avoid bogus slug guesses
        toks = [x for x in t.split() if x not in self.INTENT_NOISE]
        cleaned = " ".join(toks).strip()

        # If cleaned contains a known alias phrase, return that phrase (best match)
        for alias in sorted(self.TOPIC_ALIASES.keys(), key=len, reverse=True):
            if re.search(r"\b" + re.escape(alias) + r"\b", cleaned):
                return alias

        return cleaned or t

    def _direct_url(self, topic: str) -> str:
        key = self._normalize_topic(topic)
        if key in self.TOPIC_ALIASES:
            return f"{self.BASE_URL}/{self.TOPIC_ALIASES[key]}.html"
        for alias in sorted(self.TOPIC_ALIASES, key=len, reverse=True):
            if re.search(r"\b" + re.escape(alias) + r"\b", key):
                return f"{self.BASE_URL}/{self.TOPIC_ALIASES[alias]}.html"
        slug = key.replace(" ", "").replace("-", "")
        return f"{self.BASE_URL}/{slug}.html"

    def _search_urls(self, query: str, max_results: int = 3) -> List[str]:
        q = self._normalize_topic(query)
        params = {"v:project": "medlineplus", "v:sources": "medlineplus-bundle", "query": q}
        urls: List[str] = []
        seen = set()
        try:
            r = self.session.get(self.SEARCH_URL, params=params, timeout=10)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if "v:frame=redirect" in href or "v%3aframe=redirect" in href:
                    parsed = urlparse(href)
                    qs = parse_qs(parsed.query)
                    target = qs.get("url", [None])[0]
                    if not target:
                        continue
                    target = unquote(target)
                    if not re.match(r"https://medlineplus\.gov/(?:[a-zA-Z0-9]+|druginfo/\w+/\w+)\.html$", target):
                        continue
                    if target in seen:
                        continue
                    seen.add(target)
                    urls.append(target)
        except Exception:
            return []
        return urls[:max_results]

    def _scrape(self, url: str) -> Optional[Dict]:
        if url in self._cache:
            return self._cache[url]
        try:
            r = self.session.get(url, timeout=10)
            if r.status_code != 200:
                return None
            soup = BeautifulSoup(r.text, "html.parser")

            title = (soup.find("h1").get_text(strip=True) if soup.find("h1") else "MedlinePlus")
            parts: List[str] = []

            topic_summary = soup.find("div", {"id": "topic-summary"})
            if topic_summary:
                for child in topic_summary.children:
                    if not getattr(child, "name", None):
                        continue
                    if child.name == "h3":
                        parts.append(f"\n{child.get_text(strip=True)}")
                    elif child.name in ["p", "ul", "ol"]:
                        t = child.get_text(" ", strip=True)
                        if t and len(t) > 20:
                            parts.append(t[:500])

            if not parts:
                sections = soup.find_all("div", class_="section")
                for section in sections:
                    heading = section.find(["h2", "h3"])
                    if heading:
                        parts.append(f"\n{heading.get_text(strip=True)}")
                    body = section.find("div", class_="section-body") or section
                    for elem in body.find_all(["p", "ul", "ol"]):
                        t = elem.get_text(" ", strip=True)
                        if t and len(t) > 20:
                            parts.append(t[:500])

            if not parts:
                paras = soup.find_all("p", limit=10)
                for p in paras:
                    t = p.get_text(" ", strip=True)
                    if len(t) > 50:
                        parts.append(t)

            content = "\n\n".join(parts[:8]).strip()
            if not content:
                return None

            data = {"title": title, "url": url, "content": content[:3000]}
            self._cache[url] = data
            return data
        except Exception:
            return None

    def _rerank(self, query: str, docs: List[Document]) -> List[Document]:
        if len(docs) <= self.TOP_K:
            return docs
        pairs = [(query, d.page_content) for d in docs]
        scores = self.cross_encoder.score(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [d for d, _ in ranked[: self.TOP_K]]

    def filter_relevant_content(self, content: str, query: str, title: str, url: str) -> str:
        q = self._normalize_topic(query)

        doc = Document(page_content=content, metadata={"title": title, "url": url})
        chunks = self.splitter.split_documents([doc])

        if len(chunks) <= self.TOP_K:
            top = chunks
        else:
            store = FAISS.from_documents(chunks, self.embeddings)
            retriever = store.as_retriever(search_kwargs={"k": min(len(chunks), self.RERANK_FETCH_K)})
            cand = retriever.invoke(q)
            top = self._rerank(q, cand)

        # Print filtered chunks (assignment requirement)
        print("\n" + "=" * 80)
        print("AGENTIC TOOL — FILTERED TOP CHUNKS")
        print(f"Topic: {title} — {url}")
        for i, d in enumerate(top, 1):
            print(f"\n[{i}] {d.page_content}\n")
        print("=" * 80 + "\n")

        return "\n\n---\n\n".join(d.page_content for d in top)


_tools = MedlinePlusTools()


@tool
def fetch_url(url: str) -> str:
    """Fetch raw text from a URL (use sparingly)."""
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return r.text


@tool
def search_health_topic(topic: str) -> str:
    """Search MedlinePlus for a health topic and return filtered relevant content."""
    url = _tools._direct_url(topic)
    data = _tools._scrape(url)
    if not data:
        for u in _tools._search_urls(topic, max_results=3):
            data = _tools._scrape(u)
            if data:
                break
    if not data:
        return f"No information found for topic: {topic}."

    filtered = _tools.filter_relevant_content(
        content=data["content"], query=topic, title=data["title"], url=data["url"]
    )
    return f"[Source: {data['title']} - {data['url']}]\n{filtered}"


@tool
def search_symptoms(symptoms: str) -> str:
    """Search MedlinePlus for symptom-related info (filtered)."""
    data = _tools._scrape(_tools._direct_url(symptoms))
    if not data:
        for u in _tools._search_urls(symptoms, max_results=3):
            data = _tools._scrape(u)
            if data:
                break
    if not data:
        return f"No specific information found for: {symptoms}."

    filtered = _tools.filter_relevant_content(
        content=data["content"],
        query=symptoms,
        title=data["title"],
        url=data["url"],
    )
    return f"[Source: {data['title']} - {data['url']}]\n{filtered}"


@tool
def search_treatment_info(condition: str) -> str:
    """Search MedlinePlus for treatment-related info for a condition."""
    data = _tools._scrape(_tools._direct_url(condition))
    if not data:
        for u in _tools._search_urls(condition, max_results=3):
            data = _tools._scrape(u)
            if data:
                break
    if not data:
        return f"No treatment information found for: {condition}."

    filtered = _tools.filter_relevant_content(
        content=data["content"],
        query=f"treatment therapy medication {condition}",
        title=data["title"],
        url=data["url"],
    )
    return f"[Source: {data['title']} - {data['url']}]\n{filtered}"


@tool
def decompose_query(query: str) -> str:
    """
    Break a complex question into medical concepts + a search plan.
    Use first for multi-condition or interaction questions.
    """
    q = (query or "").lower().strip()
    q = re.sub(r"[?.,!]", "", q)

    interaction_phrases = [
        "if i have", "while on", "while taking", "can i take", "safe to take", "interact",
        "together with", "along with", "is it safe",
    ]
    is_interaction = any(p in q for p in interaction_phrases)

    chunks = re.split(r"\s+(?:and|if|while|when|but|or|plus|as well as|in addition to)\s+", q)
    chunks = [c.strip() for c in chunks if c.strip()]

    concepts: List[str] = []
    for c in chunks:
        c = re.sub(
            r"^(?:i\s+(?:have|had|am|take|use|get)\s+|(?:am|im|i'm)\s+(?:on|taking|using)\s+)",
            "",
            c,
        ).strip()
        if len(c) > 2:
            concepts.append(c)

    if is_interaction and len(concepts) >= 2:
        lines = ["QUERY TYPE: interaction — multi-hop search", f"CONCEPTS ({len(concepts)}):"]
        for i, concept in enumerate(concepts, 1):
            lines.append(f"  {i}. {concept}")
        lines.append("SEARCH STRATEGY:")
        primary = concepts[0]
        for i, secondary in enumerate(concepts[1:], 1):
            lines.append(f"  Step {i}: search '{primary} {secondary}' for safety/interaction")
        lines.append("  Final: synthesize conflicts and safety notes")
        return "\n".join(lines)

    if len(concepts) >= 2:
        lines = ["QUERY TYPE: multi-concept", f"CONCEPTS ({len(concepts)}):"]
        for i, concept in enumerate(concepts, 1):
            lines.append(f"  {i}. {concept}")
        lines.append("SEARCH STRATEGY:")
        for i, concept in enumerate(concepts, 1):
            lines.append(f"  Step {i}: search '{concept}'")
        lines.append("  Final: synthesize overlap/conflicts")
        return "\n".join(lines)

    return f"QUERY TYPE: single-concept\nSearch for: '{concepts[0] if concepts else query}'"


SYSTEM_PROMPT = """You are a healthcare information agent with access to MedlinePlus tools.

Rules:
- If the user is vague, ask 2-3 quick clarifying questions instead of searching.
- For multi-topic or interaction questions, call decompose_query first, then search concepts one-by-one.
- Use tools sparingly (usually 1 search for simple questions).
- Synthesize a single final answer.
- Cite MedlinePlus sources.
- Encourage consulting a healthcare professional for personal medical advice.

Available tools:
- decompose_query
- search_health_topic
- search_symptoms
- search_treatment_info
- fetch_url
"""


class AgenticMedlinePlusRAG:
    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.llm = ChatOpenAI(model=model_name, temperature=0.1)
        self.agent = create_agent(
            model=self.llm,
            tools=[decompose_query, search_health_topic, search_symptoms, search_treatment_info, fetch_url],
            system_prompt=SYSTEM_PROMPT,
        )
        self.chat_history: List = []
        self.last_retrieval_debug: List[Dict] = []

    def clear_history(self):
        self.chat_history = []

    def query(self, user_question: str) -> str:
        messages = list(self.chat_history[-4:]) + [HumanMessage(content=user_question)]
        result = self.agent.invoke({"messages": messages})

        debug: List[Dict] = []
        for m in result.get("messages", []):
            if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                for tc in m.tool_calls:
                    debug.append({"type": "tool_call", "tool": tc.get("name", ""), "args": tc.get("args", {})})
            elif isinstance(m, ToolMessage):
                debug.append({"type": "tool_result", "tool": m.name, "content": m.content})
        self.last_retrieval_debug = debug

        final_ai = [
            m for m in result.get("messages", [])
            if isinstance(m, AIMessage) and m.content and not getattr(m, "tool_calls", None)
        ]
        answer = final_ai[-1].content if final_ai else "No response generated."

        self.chat_history.append(HumanMessage(content=user_question))
        self.chat_history.append(AIMessage(content=answer))
        if len(self.chat_history) > 4:
            self.chat_history = self.chat_history[-4:]

        return answer