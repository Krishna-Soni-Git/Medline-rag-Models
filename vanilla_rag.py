from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

load_dotenv()


@dataclass
class PageData:
    title: str
    url: str
    content: str


class MedlinePlusScraper:
    BASE_URL = "https://medlineplus.gov"
    SEARCH_URL = "https://vsearch.nlm.nih.gov/vivisimo/cgi-bin/query-meta"

    TOPIC_ALIASES = {
        # IMPORTANT: include base topic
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

        "heart attack": "heartattack",
        "stroke": "stroke",
        "asthma": "asthma",
    }

    # Phrases that often make the slug wrong; we strip these to get the real topic.
    INTENT_NOISE = {
        "lower", "reduce", "prevent", "prevention", "naturally", "natural",
        "avoid", "stop", "help", "manage", "control", "risk", "risks",
        "diet", "exercise", "lifestyle",
    }

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (Educational MedlinePlus RAG)"})

    @staticmethod
    def _relevance_score(query: str, link_text: str, url: str) -> float:
        query_words = set(query.lower().split())
        link_words = set(link_text.lower().split())

        slug_match = re.search(r"medlineplus\.gov/(?:druginfo/\w+/)?([a-zA-Z0-9]+)\.html$", url)
        slug = slug_match.group(1).lower() if slug_match else ""

        overlap = query_words & link_words
        score = len(overlap) * 2.0

        for w in query_words:
            if w in slug:
                score += 3.0

        if query.lower() in link_text.lower():
            score += 5.0

        generic_slugs = {"heartdiseases", "heartdisease", "healthtopics"}
        if slug in generic_slugs:
            score -= 2.0

        return score

    def search_topics(self, query: str, max_results: int = 3) -> List[str]:
        params = {"v:project": "medlineplus", "v:sources": "medlineplus-bundle", "query": query}
        candidates: List[Tuple[str, str]] = []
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
                    candidates.append((target, a.get_text(strip=True)))
        except Exception:
            return []

        if not candidates:
            return []

        candidates.sort(key=lambda c: self._relevance_score(query, c[1], c[0]), reverse=True)
        return [c[0] for c in candidates[:max_results]]

    def get_topic_url(self, topic: str) -> str:
        key = topic.lower().strip()
        if key in self.TOPIC_ALIASES:
            return f"{self.BASE_URL}/{self.TOPIC_ALIASES[key]}.html"
        for alias in sorted(self.TOPIC_ALIASES, key=len, reverse=True):
            if re.search(r"\b" + re.escape(alias) + r"\b", key):
                return f"{self.BASE_URL}/{self.TOPIC_ALIASES[alias]}.html"
        slug = key.replace(" ", "").replace("-", "")
        return f"{self.BASE_URL}/{slug}.html"

    def scrape_page(self, url: str) -> Optional[PageData]:
        try:
            r = self.session.get(url, timeout=10)
            if r.status_code != 200:
                return None
            soup = BeautifulSoup(r.text, "html.parser")

            title = ""
            h1 = soup.find("h1")
            if h1:
                title = h1.get_text(strip=True)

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

            return PageData(title=title or "MedlinePlus", url=url, content=content[:3000])
        except Exception:
            return None

    def _extract_topics(self, query: str) -> List[str]:
        q = (query or "").lower().strip()
        q = re.sub(r"[?.,!]", " ", q)
        q = re.sub(r"\s+", " ", q).strip()

        # 1) First: capture any known alias phrases present in the question.
        alias_hits: List[str] = []
        for alias in sorted(self.TOPIC_ALIASES.keys(), key=len, reverse=True):
            if re.search(r"\b" + re.escape(alias) + r"\b", q):
                alias_hits.append(alias)

        # 2) If question is like "lower X naturally", extract X by stripping intent noise.
        tokens = [t for t in q.split() if t not in self.INTENT_NOISE]
        cleaned = " ".join(tokens).strip()

        # 3) Split on and/or for multi-topic questions (after cleanup)
        cleaned = re.sub(r"\s+and\s+(?=(?:its|their|the)\s+)", " ", cleaned)
        parts = re.split(r"\s+and\s+|\s+or\s+", cleaned)

        stop = {
            "what", "how", "why", "should", "can", "could", "would", "do", "does",
            "if", "i", "have", "had", "has", "am", "about", "the", "a", "an", "my",
            "is", "are", "it", "its", "to", "for", "with", "in", "on", "of", "be",
            "been", "being", "get", "getting", "when", "where", "me", "we", "they",
            "their", "tell", "know", "explain", "describe", "cause", "causes",
        }

        topics: List[str] = []
        for part in parts:
            words = [w for w in part.split() if w not in stop]
            t = " ".join(words).strip()
            if len(t) > 2:
                topics.append(t)

        # 4) Merge + dedupe (alias hits first = best)
        merged: List[str] = []
        for t in alias_hits + topics:
            t = t.strip()
            if t and t not in merged:
                merged.append(t)

        return merged if merged else [query]

    def fetch_health_info(self, query: str) -> List[Dict]:
        topics = self._extract_topics(query)
        results: List[Dict] = []
        seen_urls = set()

        for topic in topics:
            direct_url = self.get_topic_url(topic)
            if direct_url not in seen_urls:
                page = self.scrape_page(direct_url)
                if page and page.content:
                    results.append(page.__dict__)
                    seen_urls.add(direct_url)
                    continue

            for u in self.search_topics(topic, max_results=3):
                if u in seen_urls:
                    continue
                page = self.scrape_page(u)
                if page and page.content:
                    results.append(page.__dict__)
                    seen_urls.add(u)
                    break

        # multi-topic: also try combined query (helps “bipolar disorder and insomnia”)
        if len(topics) > 1:
            for u in self.search_topics(query, max_results=2):
                if u in seen_urls:
                    continue
                page = self.scrape_page(u)
                if page and page.content:
                    results.append(page.__dict__)
                    seen_urls.add(u)

        return results


class VanillaRAG:
    TOP_K = 4
    RERANK_FETCH_K = 10

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.scraper = MedlinePlusScraper()
        self.llm = ChatOpenAI(model=model_name, temperature=0.1)

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self.cross_encoder = HuggingFaceCrossEncoder(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        self.last_retrieval_debug: List[Dict] = []

    def _rerank(self, query: str, docs: List[Document]) -> List[Document]:
        if len(docs) <= self.TOP_K:
            return docs
        pairs = [(query, d.page_content) for d in docs]
        scores = self.cross_encoder.score(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [d for d, _ in ranked[: self.TOP_K]]

    @staticmethod
    def _format_context_and_sources(docs: List[Document]) -> tuple[str, List[Dict]]:
        sources: List[Dict] = []
        seen = set()
        parts: List[str] = []
        for d in docs:
            url = d.metadata.get("url", "")
            title = d.metadata.get("title", "MedlinePlus")
            if url and url not in seen:
                sources.append({"title": title, "url": url})
                seen.add(url)
            parts.append(f"[Source: {title}]\n{d.page_content}")
        return "\n\n---\n\n".join(parts), sources

    def query(self, user_question: str) -> str:
        health_info = self.scraper.fetch_health_info(user_question)
        self.last_retrieval_debug = health_info

        if not health_info:
            return (
                "I couldn't find relevant information on MedlinePlus for your question. "
                "Please try rephrasing or consult a healthcare professional."
            )

        docs: List[Document] = []
        for info in health_info:
            content = info.get("content", "")
            if not content:
                continue
            docs.append(
                Document(
                    page_content=content,
                    metadata={"title": info.get("title", "MedlinePlus"), "url": info.get("url", "")},
                )
            )

        chunks = self.splitter.split_documents(docs)

        if len(chunks) <= self.TOP_K:
            top_docs = chunks
        else:
            store = FAISS.from_documents(chunks, self.embeddings)
            retriever = store.as_retriever(search_kwargs={"k": min(len(chunks), self.RERANK_FETCH_K)})
            cand = retriever.invoke(user_question)
            top_docs = self._rerank(user_question, cand)

        # Print retrieved chunks (assignment requirement)
        print("\n" + "=" * 80)
        print("VANILLA RAG — RETRIEVED TOP CHUNKS")
        for i, d in enumerate(top_docs, 1):
            print(f"\n[{i}] {d.metadata.get('title','MedlinePlus')} — {d.metadata.get('url','')}\n{d.page_content}\n")
        print("=" * 80 + "\n")

        context, sources = self._format_context_and_sources(top_docs)

        prompt = ChatPromptTemplate.from_template(
            "You are a careful healthcare information assistant.\n"
            "Use ONLY the context from MedlinePlus.\n"
            "If multiple topics, cover each and explain overlap.\n"
            "Be concise and practical. Encourage seeing a clinician for personalized advice.\n\n"
            "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )

        chain = prompt | self.llm | StrOutputParser()
        response = chain.invoke({"context": context, "question": user_question})

        if sources:
            response += "\n\n**Relevant MedlinePlus Articles:**"
            for s in sources:
                response += f"\n- [{s['title']}]({s['url']})"

        return response