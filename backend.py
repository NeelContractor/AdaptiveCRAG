from typing import List, TypedDict
from pydantic import BaseModel
import re
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

UPPER_TH = 0.7
LOWER_TH = 0.3

llm = ChatOllama(model="qwen3:0.6b", base_url="http://localhost:11434", temperature=0)
embeddings = OllamaEmbeddings(model="nomic-embed-text")
tavily = TavilySearchResults(max_results=5)


# ──────────────────────────────────────────────
# 1.  Index builder  (called once per session)
# ──────────────────────────────────────────────
def build_retriever(pdf_paths: List[str]):
    """
    Accept a list of PDF file paths (or UploadedFile-like objects with a
    `.read()` method), build a FAISS index, and return a retriever.
    """
    all_docs: List[Document] = []

    for p in pdf_paths:
        # Support raw paths OR Streamlit UploadedFile objects
        if isinstance(p, str):
            loader = PyPDFLoader(p)
            all_docs.extend(loader.load())
        else:
            # Streamlit UploadedFile → dump to a temp file, then load
            suffix = os.path.splitext(p.name)[-1] if hasattr(p, "name") else ".pdf"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(p.read())
                tmp_path = tmp.name
            all_docs.extend(PyPDFLoader(tmp_path).load())
            os.unlink(tmp_path)

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=900, chunk_overlap=150
    ).split_documents(all_docs)

    for d in chunks:
        d.page_content = (
            d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
        )

    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})


# ──────────────────────────────────────────────
# 2.  State
# ──────────────────────────────────────────────
class State(TypedDict):
    question: str
    docs: List[Document]
    good_docs: List[Document]
    verdict: str
    reason: str
    strips: List[str]
    kept_strips: List[str]
    refined_context: str
    web_query: str
    web_docs: List[Document]
    answer: str


# ──────────────────────────────────────────────
# 3.  Prompts & chains
# ──────────────────────────────────────────────

# FIX 1: Use a plain-text prompt instead of structured output for doc eval.
# Small models like qwen3:0.6b fail JSON schema constraints reliably,
# which causes all scores to default to 0 → everything routed to web search
# → empty context → "I don't know".
doc_eval_prompt_simple = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rate how relevant this chunk is to answering the question.\n"
        "Reply with ONLY a single decimal number between 0.0 and 1.0.\n"
        "No explanation, no extra text — just the number.",
    ),
    ("human", "Question: {question}\n\nChunk:\n{chunk}"),
])


def safe_eval_doc(question: str, chunk: str) -> float:
    """Score a doc chunk; return 0.0 on any parse/model failure."""
    try:
        out = (doc_eval_prompt_simple | llm).invoke(
            {"question": question, "chunk": chunk}
        )
        # Grab the first token that looks like a float
        text = out.content.strip().split()[0].rstrip(".,;")
        score = float(text)
        return max(0.0, min(1.0, score))
    except Exception:
        return 0.0


# FIX 4: Robust filter — keep sentence on any model failure instead of
# silently dropping everything and producing empty context.
filter_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Does this sentence directly help answer the question?\n"
        "Reply with ONLY 'yes' or 'no'.",
    ),
    ("human", "Question: {question}\n\nSentence:\n{sentence}"),
])


def safe_keep(question: str, sentence: str) -> bool:
    """Return True if the sentence should be kept; default True on failure."""
    try:
        out = (filter_prompt | llm).invoke(
            {"question": question, "sentence": sentence}
        )
        return out.content.strip().lower().startswith("y")
    except Exception:
        return True  # keep on failure rather than discard everything


class WebQuery(BaseModel):
    query: str


rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rewrite the user question into a web search query composed of keywords.\n"
        "Rules:\n"
        "- Keep it short (6-14 words).\n"
        "- If the question implies recency, add a constraint like (last 30 days).\n"
        "- Do NOT answer the question.\n"
        "- Return JSON with a single key: query",
    ),
    ("human", "Question: {question}"),
])
rewrite_chain = rewrite_prompt | llm.with_structured_output(WebQuery)


def safe_rewrite(question: str) -> str:
    """Rewrite question to a web query; fall back to original on failure."""
    try:
        out = rewrite_chain.invoke({"question": question})
        return out.query
    except Exception:
        return question


answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant. Answer using the provided context.\n"
        "If the context is empty or insufficient, say: 'I don't know.'",
    ),
    ("human", "Question: {question}\n\nContext:\n{context}"),
])


def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


# ──────────────────────────────────────────────
# 4.  Graph factory  (one graph per retriever)
# ──────────────────────────────────────────────
def build_graph(retriever):
    """Build and compile the LangGraph pipeline for the given retriever."""

    def retrieve_node(state: State) -> State:
        return {"docs": retriever.invoke(state["question"])}

    def eval_each_doc_node(state: State) -> State:
        q = state["question"]
        scores: List[float] = []
        good: List[Document] = []

        for d in state["docs"]:
            # FIX 1 applied: use safe_eval_doc instead of structured-output chain
            score = safe_eval_doc(q, d.page_content)
            scores.append(score)
            if score > LOWER_TH:
                good.append(d)

        if any(s > UPPER_TH for s in scores):
            return {
                "good_docs": good,
                "verdict": "CORRECT",
                "reason": f"At least one chunk scored > {UPPER_TH}.",
            }

        if scores and all(s < LOWER_TH for s in scores):
            return {
                "good_docs": [],
                "verdict": "INCORRECT",
                "reason": f"All chunks scored < {LOWER_TH}.",
            }

        return {
            "good_docs": good,
            "verdict": "AMBIGUOUS",
            "reason": f"No chunk > {UPPER_TH}, but not all < {LOWER_TH}.",
        }

    def refine(state: State) -> State:
        q = state["question"]
        verdict = state.get("verdict", "")

        # FIX 2: Use .get(...) or [] so stale/missing keys don't silently
        # produce empty context when web_docs haven't been fetched yet.
        web_docs = state.get("web_docs") or []
        good_docs = state.get("good_docs") or []

        if verdict == "CORRECT":
            docs_to_use = good_docs
        elif verdict == "INCORRECT":
            docs_to_use = web_docs
        else:  # AMBIGUOUS — merge both sources
            docs_to_use = good_docs + web_docs

        context = "\n\n".join(d.page_content for d in docs_to_use).strip()
        strips = decompose_to_sentences(context)

        # FIX 4 applied: safe_keep defaults to True on model failure
        kept = [s for s in strips if safe_keep(q, s)]

        # Safety net: if the filter dropped everything, fall back to full context
        if not kept and strips:
            kept = strips

        return {
            "strips": strips,
            "kept_strips": kept,
            "refined_context": "\n".join(kept).strip(),
        }

    def rewrite_query_node(state: State) -> State:
        # FIX 4 applied: safe_rewrite falls back to original question on failure
        query = safe_rewrite(state["question"])
        return {"web_query": query}

    def web_search_node(state: State) -> State:
        q = state.get("web_query") or state["question"]
        results = tavily.invoke({"query": q})
        web_docs = []
        for r in results or []:
            text = (
                f"TITLE: {r.get('title','')}\n"
                f"URL: {r.get('url','')}\n"
                f"CONTENT:\n{r.get('content','') or r.get('snippet','')}"
            )
            web_docs.append(
                Document(
                    page_content=text,
                    metadata={"url": r.get("url", ""), "title": r.get("title", "")},
                )
            )
        return {"web_docs": web_docs}

    def generate(state: State) -> State:
        context = state.get("refined_context", "").strip()
        out = (answer_prompt | llm).invoke(
            {"question": state["question"], "context": context or "No context available."}
        )
        return {"answer": out.content}

    # FIX 3: AMBIGUOUS also needs web search — route it through rewrite_query
    # just like INCORRECT. Only CORRECT skips web search.
    def route_after_eval(state: State) -> str:
        return "refine" if state["verdict"] == "CORRECT" else "rewrite_query"

    g = StateGraph(State)
    g.add_node("retrieve",      retrieve_node)
    g.add_node("eval_each_doc", eval_each_doc_node)
    g.add_node("rewrite_query", rewrite_query_node)
    g.add_node("web_search",    web_search_node)
    g.add_node("refine",        refine)
    g.add_node("generate",      generate)

    g.add_edge(START,            "retrieve")
    g.add_edge("retrieve",       "eval_each_doc")
    g.add_conditional_edges(
        "eval_each_doc",
        route_after_eval,
        {"refine": "refine", "rewrite_query": "rewrite_query"},
    )
    g.add_edge("rewrite_query",  "web_search")
    g.add_edge("web_search",     "refine")
    g.add_edge("refine",         "generate")
    g.add_edge("generate",       END)

    return g.compile()


# ──────────────────────────────────────────────
# 5.  Convenience runner
# ──────────────────────────────────────────────
def run_query(app, question: str) -> dict:
    return app.invoke(
        {
            "question":        question,
            "docs":            [],
            "good_docs":       [],
            "verdict":         "",
            "reason":          "",
            "strips":          [],
            "kept_strips":     [],
            "refined_context": "",
            "web_query":       "",
            "web_docs":        [],
            "answer":          "",
        }
    )


# ──────────────────────────────────────────────
# 6.  CLI smoke-test (optional)
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    pdf_paths = sys.argv[1:] or [
        "./documents/book1.pdf",
        "./documents/book2.pdf",
        "./documents/book3.pdf",
    ]
    print(f"Building index from: {pdf_paths}")
    retriever = build_retriever(pdf_paths)
    app = build_graph(retriever)

    res = run_query(app, "Batch normalization vs layer normalization")
    print("VERDICT:", res["verdict"])
    print("REASON :", res["reason"])
    print("WEB_Q  :", res["web_query"])
    print("\nANSWER :\n", res["answer"])