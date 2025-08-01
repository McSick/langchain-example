#!/usr/bin/env python
"""
LangChain + OpenTelemetry Demo (multi‑run, Honeycomb BubbleUp)
============================================================

This script executes **four different agent runs**—one happy‑path and three
"interesting" variants (calculator error, Wikipedia miss, and a Honeycomb‑focused
question)—so you can demonstrate drift/anomalies with **Honeycomb BubbleUp**.

Each run is wrapped in an OpenTelemetry **root span** whose attributes label the
scenario, making it easy to group and compare in Honeycomb.

-------
Setup
-------
1. **Virtualenv** (Python ≥ 3.10)
2. **Install**:

   ```bash
   pip install 'langchain==0.3.*' \
               'langchain[otel]' \
               'langchain-openai==0.3.*' \
               'langchain-community==0.3.*' \
               'langchain-huggingface' \
               'langchain-text-splitters' \
               'sentence-transformers' \
               'opentelemetry-sdk' \
               'opentelemetry-exporter-otlp-proto-http' \
               faiss-cpu wikipedia
   ```
3. **API keys & tracing**

   ```bash
   # OpenAI + LangSmith (for LC traces)
   export OPENAI_API_KEY=sk-…
   export LANGCHAIN_API_KEY=ls-…
   export LANGCHAIN_TRACING_V2=true
   export LANGSMITH_OTEL_ENABLED="true"
   export LANGSMITH_PROJECT="...your project name..."
   export LANGSMITH_ENDPOINT="https://api.smith.langchain.com"

   # Honeycomb OTLP endpoint + dataset
   export HONEYCOMB_API_KEY=…        # your Honeycomb Env key
   export OTEL_EXPORTER_OTLP_ENDPOINT=https://api.honeycomb.io
   export OTEL_EXPORTER_OTLP_HEADERS="x-honeycomb-team=${HONEYCOMB_API_KEY}"
   ```
4. **Run**:

   ```bash
   python langchain_tracing_demo.py
   ```
5. In **Honeycomb**, use **BubbleUp** in the Traces view to compare spans with
   differing `scenario` attributes (e.g., error vs. happy‑path).
"""

from __future__ import annotations

import re
import uuid
from typing import List

# ───── LangChain imports ────────────────────────────────────────────────────────────
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# ───── OpenTelemetry setup ─────────────────────────────────────────────────────────
try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    resource = Resource.create({"service.name": "langchain-demo"})
    provider = TracerProvider(resource=resource)
    processor = BatchSpanProcessor(OTLPSpanExporter())
    provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)
    tracer = trace.get_tracer(__name__)
except ModuleNotFoundError:
    tracer = None  # Fallback if OTEL deps missing

# ----------------------------------------------------------------------------------
# 1.  Custom tools
# ----------------------------------------------------------------------------------
wiki = WikipediaAPIWrapper(lang="en", doc_content=True)


@tool("wiki_search", return_direct=False)
def wiki_search(query: str) -> str:
    """Search Wikipedia and return the summary of the top article."""
    return wiki.run(query)


@tool("calculator", return_direct=False)
def calculator(expr: str) -> str:
    """Safely evaluate a math expression and return the result."""
    if not re.match(r"^[0-9+\-*/(). ]+$", expr):
        raise ValueError("Expression contains invalid characters.")
    return str(eval(expr))


# ----------------------------------------------------------------------------------
# 2.  Tiny in‑memory vector store (RAG)
# ----------------------------------------------------------------------------------
raw_docs = [
    """Honeycomb.io is a cloud‑native observability platform focused on high‑cardinality, exploratory debugging for distributed systems.""",
    """Honeycomb pioneered the concept of *Observability as Exploration*, enabling engineers to ask arbitrary questions using column‑oriented event data and see results in seconds.""",
    """OpenTelemetry (OTel) is the vendor‑neutral standard Honeycomb recommends for instrumenting applications; Honeycomb's Refinery and sampling strategies help control trace volume and cost while retaining debugging fidelity.""",
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    cache_folder=".cache",
)

texts = RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=20).split_text("\n\n".join(raw_docs))
vectorstore = FAISS.from_texts(texts, embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", k=2)


@tool("rag_search", return_direct=False)
def rag_search(question: str) -> str:
    """Search the demo knowledge base and return relevant context."""
    docs = retriever.invoke(question)
    return "\n---\n".join(d.page_content for d in docs)


# ----------------------------------------------------------------------------------
# 3.  Build the agent
# ----------------------------------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

tools = [wiki_search, calculator, rag_search]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Use the provided tools when helpful."),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_openai_tools_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ----------------------------------------------------------------------------------
# 4.  Scenarios to run (happy path + anomalies)
# ----------------------------------------------------------------------------------
scenarios = {
    "happy_path": (
        "Using no more than three paragraphs, explain why the sky is blue. "
        "Then, search Wikipedia for 'Isaac Newton' and tell me the year he was born. "
        "Multiply that year by the number of letters in his last name, and give the final answer. "
        "Finally, find two facts about Honeycomb.io from the knowledge base."
    ),
    "calc_error": (
        "Please add 2 and 'apple' using the calculator tool then summarize why that failed."
    ),
    "wiki_miss": (
        "Search Wikipedia for the fictional planet 'Zargoth' and return basic facts about it."
    ),
    "hny_fact": (
        "Find three short bullet points that describe Observability as Exploration from the knowledge base."
    ),
}

# ----------------------------------------------------------------------------------
# 5.  Run them and emit spans
# ----------------------------------------------------------------------------------

def run_scenario(name: str, question: str):
    run_id = str(uuid.uuid4())
    if tracer:
        span_cm = tracer.start_as_current_span(
            "demo_run",
            attributes={"scenario": name, "run_id": run_id},
        )
    else:
        # Dummy context manager if OTEL not configured
        from contextlib import nullcontext
        span_cm = nullcontext()

    with span_cm:
        try:
            result = executor.invoke({"input": question})
            print(f"\n=== {name.upper()} RESPONSE ===\n")
            print(result["output"])
        except Exception as exc:
            print(f"\n=== {name.upper()} ERROR ===\n{exc}\n")
            # BubbleUp can surface error spans; propagate exception so OTEL records it
            raise


if __name__ == "__main__":
    for name, q in scenarios.items():
        try:
            run_scenario(name, q)
        except Exception:
            # Continue to next scenario even if one fails
            continue
