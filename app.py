import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessageChunk, ToolMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from agent import build_agent
from i18n import LANGUAGES, TEXT, default_language
from rag import SUPPORTED_TYPES, DocumentError, DocumentIndex, source_label

load_dotenv()


def t(key, **values):
    """Return UI text in the selected language."""
    return TEXT[st.session_state.language][key].format(**values)


def show_demo():
    """Fill the page with the demo, which needs no API key."""
    st.html(
        """<style>
        [data-testid="stMainBlockContainer"] {max-width: none; padding: 3.75rem 0 0}
        [data-testid="stMainBlockContainer"] iframe {
            display: block; height: calc(100dvh - 3.75rem)
        }
        </style>"""
    )
    page = Path(__file__).parent / "demo" / "index.html"
    st.iframe(page.read_text(encoding="utf-8"), height=700)


def init_session():
    temperature = os.getenv("OPENAI_API_TEMPERATURE")
    model = ChatOpenAI(
        model=os.environ["OPENAI_API_MODEL"],
        temperature=float(temperature) if temperature else None,
        streaming=True,
    )
    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small",
        # Chunks are far below the per-input token limit, so skip the token count.
        check_embedding_ctx_length=False,
        # Keeps each request below the API's total token limit.
        chunk_size=200,
    )
    index = DocumentIndex(embeddings)
    st.session_state.agent = build_agent(model, index)
    st.session_state.index = index
    st.session_state.messages = []


def sync_documents(files):
    """Make the index match the files currently in the uploader."""
    index = st.session_state.index
    for file_id in index.file_ids - {f.file_id for f in files}:
        index.remove(file_id)
    for file in files:
        if file.file_id in index.file_ids:
            continue
        try:
            with st.spinner(t("loading", name=file.name)):
                index.add(file.file_id, file.name, file.getvalue())
        except DocumentError as error:
            st.error(f"{file.name}: {t(str(error))}")
        except Exception as error:
            st.error(f"{file.name}: {error}")


def show_sources(sources):
    if sources:
        with st.expander(t("sources")):
            for source in sources:
                st.caption(source["label"])
                st.text(source["text"])


def answer(history):
    """Stream the agent's reply into the page; return its text and sources."""
    status = st.container()
    placeholder = st.empty()
    text, message_id, sources = "", None, []
    for message, _ in st.session_state.agent.stream(
        {"messages": history}, stream_mode="messages"
    ):
        if isinstance(message, ToolMessage):
            status.caption(t(message.name))
            for doc in message.artifact or []:
                source = {"label": source_label(doc), "text": doc.page_content}
                if source not in sources:
                    sources.append(source)
        elif isinstance(message, AIMessageChunk):
            if message.id != message_id:  # a new model turn replaces the last one
                text, message_id = "", message.id
            text += message.text
            placeholder.markdown(text)
    return text, sources


missing = [
    name for name in ("OPENAI_API_KEY", "OPENAI_API_MODEL") if not os.getenv(name)
]
if missing:
    logging.warning("Showing the demo. Not set: %s", ", ".join(missing))
    show_demo()
    st.stop()

if "language" not in st.session_state:
    st.session_state.language = default_language(st.context.locale)

st.title("RAG Chatbot")

with st.sidebar:
    st.radio(
        "Language / 言語",
        LANGUAGES,
        format_func=LANGUAGES.get,
        key="language",
        horizontal=True,
    )

if "agent" not in st.session_state:
    init_session()

with st.sidebar:
    st.header(t("documents"))
    sync_documents(
        st.file_uploader(
            t("upload"),
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            key="files",
        )
    )
    st.caption(t("indexed", count=len(st.session_state.index.file_ids)))

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

if prompt := st.chat_input(t("ask"), key="prompt"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]
        try:
            text, sources = answer(history)
        except Exception as error:
            st.error(t("answer_failed", error=error))
            st.stop()
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": sources}
    )
