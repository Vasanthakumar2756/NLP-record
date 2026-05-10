from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st

from src.config import APP_DESCRIPTION, APP_TITLE, CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, QA_MODEL
from src.demo_content import DEMO_PAPER_TEXT
from src.processing import DocumentChunk, chunk_pages, extract_pdf_pages, infer_title, make_demo_pages, summarize_chunks
from src.qa import QuestionAnswerer, load_qa_pipeline
from src.retrieval import SemanticRetriever, load_embedding_model


st.set_page_config(page_title=APP_TITLE, page_icon=" ", layout="wide")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #f7f3ea;
            --panel: #fffdf8;
            --ink: #23313a;
            --muted: #61717a;
            --teal: #2f6f73;
            --coral: #d08c60;
            --plum: #6c5b7b;
            --green: #88a550;
            --border: #ded5c6;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(208, 140, 96, 0.12), transparent 26%),
                radial-gradient(circle at top right, rgba(47, 111, 115, 0.12), transparent 22%),
                linear-gradient(180deg, #f6f1e8 0%, #f9f6f0 100%);
            color: var(--ink);
        }
        .hero {
            background: linear-gradient(135deg, rgba(35,49,58,0.98), rgba(47,111,115,0.95));
            border-radius: 18px;
            padding: 1.4rem 1.6rem 1.2rem;
            color: white;
            box-shadow: 0 18px 45px rgba(35,49,58,0.18);
            margin-bottom: 1rem;
        }
        .hero h1 {
            margin: 0;
            font-size: 2.25rem;
            line-height: 1.05;
        }
        .hero p {
            margin: 0.55rem 0 0;
            font-size: 1rem;
            color: rgba(255,255,255,0.85);
            max-width: 52rem;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 0.6rem 0 1.2rem;
        }
        .metric-card {
            background: rgba(255,255,255,0.92);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1rem 1.1rem;
        }
        .metric-card .label {
            color: var(--muted);
            font-size: 0.88rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .metric-card .value {
            color: var(--ink);
            font-size: 1.85rem;
            font-weight: 800;
            margin-top: 0.2rem;
        }
        .metric-card .note {
            color: var(--muted);
            font-size: 0.88rem;
            margin-top: 0.18rem;
        }
        .answer-card {
            background: var(--panel);
            border: 1px solid var(--border);
            border-left: 6px solid var(--teal);
            border-radius: 16px;
            padding: 1rem 1.2rem;
            box-shadow: 0 10px 24px rgba(35,49,58,0.06);
        }
        .answer-card .heading {
            color: var(--muted);
            font-size: 0.88rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .answer-card .answer {
            color: var(--ink);
            font-size: 1.15rem;
            font-weight: 700;
            line-height: 1.5;
            margin-top: 0.35rem;
        }
        .citation-chip {
            display: inline-block;
            padding: 0.3rem 0.65rem;
            border-radius: 999px;
            background: rgba(47,111,115,0.1);
            color: var(--teal);
            font-size: 0.83rem;
            font-weight: 700;
            margin-right: 0.45rem;
        }
        .history-item {
            background: rgba(255,255,255,0.9);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
        }
        .history-item .question {
            color: var(--ink);
            font-weight: 700;
        }
        .history-item .response {
            color: var(--muted);
            margin-top: 0.28rem;
            line-height: 1.45;
        }
        @media (max-width: 900px) {
            .metric-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_retriever() -> SemanticRetriever:
    encoder = load_embedding_model(EMBEDDING_MODEL)
    return SemanticRetriever(encoder=encoder)


@st.cache_resource(show_spinner=False)
def get_answerer() -> QuestionAnswerer:
    qa_pipeline = load_qa_pipeline(QA_MODEL)
    return QuestionAnswerer(qa_pipeline=qa_pipeline)


def initialize_state() -> None:
    defaults = {
        "indexed_title": None,
        "chunks": [],
        "retriever": None,
        "stats": None,
        "history": [],
        "source_fingerprint": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_hero() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>{APP_TITLE}</h1>
            <p>{APP_DESCRIPTION}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(stats: dict) -> None:
    blocks = [
        ("Pages", str(stats["pages"]), "Source pages or sections"),
        ("Chunks", str(stats["chunks"]), "Indexed retrieval units"),
        ("Avg Words", str(stats["avg_chunk_words"]), "Per chunk after splitting"),
        ("Sections", str(stats["section_count"]), "Detected section labels"),
    ]
    html = '<div class="metric-grid">'
    for label, value, note in blocks:
        html += f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="note">{note}</div>
        </div>
        """
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def source_pages_from_sidebar() -> tuple[str, list[dict], str]:
    source = st.sidebar.radio("Document source", ["Demo paper", "Upload PDF"], index=0)
    if source == "Demo paper":
        title = infer_title(DEMO_PAPER_TEXT)
        return title, make_demo_pages(DEMO_PAPER_TEXT), "demo-paper-v1"

    uploaded_file = st.sidebar.file_uploader("Upload research paper PDF", type=["pdf"])
    if uploaded_file is None:
        st.info("Upload a PDF or switch to the bundled demo paper to begin.")
        return "", [], ""

    data = uploaded_file.getvalue()
    title = uploaded_file.name.rsplit(".", 1)[0]
    pages = extract_pdf_pages(BytesIO(data))
    fingerprint = f"{uploaded_file.name}:{len(data)}"
    return title, pages, fingerprint


def index_document(title: str, pages: list[dict], fingerprint: str, chunk_size: int, overlap: int) -> None:
    with st.spinner("Indexing document and building semantic search..."):
        chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
        retriever = get_retriever()
        retriever.build(chunks)
        st.session_state["indexed_title"] = title
        st.session_state["chunks"] = chunks
        st.session_state["retriever"] = retriever
        st.session_state["stats"] = summarize_chunks(chunks, page_count=len(pages))
        st.session_state["source_fingerprint"] = fingerprint
        st.session_state["history"] = []


def result_to_frame(chunks: list[DocumentChunk]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "chunk_id": chunk.chunk_id,
                "section": chunk.section,
                "page": chunk.page_number or "-",
                "words": chunk.word_count,
                "preview": chunk.text[:160] + ("..." if len(chunk.text) > 160 else ""),
            }
            for chunk in chunks
        ]
    )


def render_answer(question: str, answer_bundle: dict, retrieved: list[DocumentChunk]) -> None:
    best = answer_bundle["best_answer"]
    st.markdown(
        f"""
        <div class="answer-card">
            <div class="heading">Answer</div>
            <div class="answer">{best["answer"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <span class="citation-chip">Confidence {best["score"]:.3f}</span>
        <span class="citation-chip">{best["section"]}</span>
        <span class="citation-chip">Page {best["page_label"]}</span>
        """,
        unsafe_allow_html=True,
    )
    st.caption("The answer is extracted from the highest scoring retrieved chunk.")
    st.markdown("**Supporting Evidence**")
    st.write(best["context"])

    with st.expander("Retrieved chunks"):
        for rank, chunk in enumerate(retrieved, start=1):
            st.markdown(f"**{rank}. {chunk.section} | Page {chunk.page_number or '-'} | Chunk {chunk.chunk_id}**")
            st.write(chunk.text)

    st.session_state["history"].insert(
        0,
        {
            "question": question,
            "answer": best["answer"],
            "section": best["section"],
            "page": best["page_label"],
            "score": round(best["score"], 3),
        },
    )


def render_history() -> None:
    if not st.session_state["history"]:
        return
    st.markdown("**Recent Questions**")
    for item in st.session_state["history"][:6]:
        st.markdown(
            f"""
            <div class="history-item">
                <div class="question">{item["question"]}</div>
                <div class="response">{item["answer"]}</div>
                <div class="response">Section: {item["section"]} | Page: {item["page"]} | Confidence: {item["score"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    initialize_state()
    inject_styles()
    render_hero()

    st.sidebar.header("Index Settings")
    chunk_size = st.sidebar.slider("Chunk size (words)", min_value=90, max_value=260, value=CHUNK_SIZE, step=10)
    overlap = st.sidebar.slider("Chunk overlap (words)", min_value=15, max_value=80, value=CHUNK_OVERLAP, step=5)
    top_k = st.sidebar.slider("Top K retrieved chunks", min_value=2, max_value=8, value=4, step=1)
    st.sidebar.caption(f"Embedding model: `{EMBEDDING_MODEL}`")
    st.sidebar.caption(f"QA model: `{QA_MODEL}`")

    title, pages, fingerprint = source_pages_from_sidebar()
    can_index = bool(pages)
    index_clicked = st.sidebar.button("Index document", type="primary", use_container_width=True, disabled=not can_index)

    if can_index and (index_clicked or fingerprint != st.session_state["source_fingerprint"]):
        index_document(title, pages, fingerprint, chunk_size, overlap)

    if st.session_state["stats"] is None:
        st.markdown("### How to use")
        st.write("Choose the bundled demo paper or upload a research paper PDF, click **Index document**, then ask questions about the paper.")
        return

    st.markdown(f"### Indexed Document: `{st.session_state['indexed_title']}`")
    render_metrics(st.session_state["stats"])

    col_left, col_right = st.columns([1.35, 1], gap="large")
    with col_left:
        st.markdown("**Ask a Question**")
        question = st.text_input(
            "Question",
            placeholder="What is the main contribution of the paper?",
            label_visibility="collapsed",
        )
        ask = st.button("Generate grounded answer", type="primary", use_container_width=True)
        if ask:
            if not question.strip():
                st.warning("Enter a question first.")
            else:
                with st.spinner("Retrieving evidence and answering..."):
                    retrieved = st.session_state["retriever"].search(question, top_k=top_k)
                    answer_bundle = get_answerer().answer(question, retrieved)
                render_answer(question, answer_bundle, retrieved)
        render_history()

    with col_right:
        st.markdown("**Index Overview**")
        chunk_frame = result_to_frame(st.session_state["chunks"])
        st.dataframe(chunk_frame, hide_index=True, use_container_width=True, height=420)
        st.download_button(
            "Download chunk index as CSV",
            chunk_frame.to_csv(index=False).encode("utf-8"),
            file_name="chunk_index.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
