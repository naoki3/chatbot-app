import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessageChunk, ToolMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from agent import build_agent
from rag import SUPPORTED_TYPES, DocumentIndex, source_label

load_dotenv()

TOOL_LABELS = {
    "search_documents": "文書を検索しました",
    "web_search": "Webを検索しました",
    "search_wikipedia": "Wikipediaを検索しました",
}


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
            with st.spinner(f"{file.name} を読み込み中..."):
                index.add(file.file_id, file.name, file.getvalue())
        except Exception as error:
            st.error(f"{file.name}: {error}")


def show_sources(sources):
    if sources:
        with st.expander("検索でヒットした箇所"):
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
            status.caption(TOOL_LABELS.get(message.name, message.name))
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


st.title("RAG Chatbot")

if "agent" not in st.session_state:
    missing = [
        name for name in ("OPENAI_API_KEY", "OPENAI_API_MODEL") if not os.getenv(name)
    ]
    if missing:
        st.error("環境変数を設定してください: " + ", ".join(missing))
        st.stop()
    init_session()

with st.sidebar:
    st.header("文書")
    sync_documents(
        st.file_uploader(
            "質問したい文書を追加", type=SUPPORTED_TYPES, accept_multiple_files=True
        )
    )
    st.caption(f"{len(st.session_state.index.file_ids)} 件を検索対象にしています")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

if prompt := st.chat_input("質問を入力"):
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
            st.error(f"回答を生成できませんでした: {error}")
            st.stop()
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": sources}
    )
