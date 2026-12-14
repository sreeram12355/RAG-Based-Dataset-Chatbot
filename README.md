# RAG college FAQ chatbot

Answers questions strictly from a CSV/JSON dataset.

## Setup (Python 3.10+)
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env            # Windows: copy .env.example .env

Put a free key from https://console.groq.com in `.env`. For a local model instead,
install Ollama, run `ollama pull llama3.2` and choose Ollama in the sidebar.

## Run
    streamlit run app.py            # chatbot
    python evaluate.py              # writes test_report.md

The first run downloads the embedding model, so it needs internet.

## Architecture
Question -> MiniLM embedding -> FAISS (cosine) -> top-k records -> LLM prompt -> answer -> Streamlit

## How it stays grounded
1. Records below the similarity threshold are dropped. If none remain, the LLM is not called.
2. The system prompt allows only the retrieved context and fixes the refusal sentence.
3. Temperature is 0, and the records sent to the model are shown as sources.

These reduce hallucination but cannot guarantee it, so test with out-of-dataset questions.

## Dataset
`data/college_faq.csv` is synthetic data about a fictional college. It includes one
duplicate and one incomplete row to demonstrate cleaning (22 rows become 20).

## Limitations
Each question is handled on its own (history is displayed, not sent to the model).
