# RAG Chatbot

An AI chatbot built with **Python and Streamlit** that answers questions about the documents you upload.

---

## Overview

- Upload PDF, TXT or Markdown files in the sidebar. They are split into chunks, embedded with the OpenAI API and kept in an in-memory vector store.
- An agent searches those chunks to answer, and can also use web search (DuckDuckGo) and Wikipedia.
- The interface switches between Japanese and English, starting in the browser's language.
- The excerpts that were retrieved are shown under each answer.

Documents and chat history last only for the browser session. The text of uploaded files is sent to the OpenAI API. Scanned PDFs without a text layer are not supported.

---

## Demo

The app shows a demo when `OPENAI_API_KEY` or `OPENAI_API_MODEL` is not set. You can also open `demo/index.html` directly in a browser. It shows how the app works in Japanese and English without calling any AI: answers are prepared in advance and the documents are fictional.

---

## Setup

Requires Python 3.10 or later (tested on 3.10, 3.13 and 3.14).

```bash
pip install -r requirements.txt
cp .env.example .env   # then set OPENAI_API_KEY and OPENAI_API_MODEL
streamlit run app.py
```

Run the tests with `pip install pytest && python -m pytest`.

---

## Files

- `app.py`: Streamlit UI
- `agent.py`: agent, system prompt and tools
- `i18n.py`: interface text in Japanese and English
- `rag.py`: document loading, chunking and vector search

---

## Technologies Used

- Python
- Streamlit
- LangChain
- OpenAI API (chat and embeddings)
