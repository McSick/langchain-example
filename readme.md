# Setup  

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

## Screenshots

![](goodtrace.png?raw=true)
![](bubbleup.png?raw=true)
![](errortrace.png?raw=true)

