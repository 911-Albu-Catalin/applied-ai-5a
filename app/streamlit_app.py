"""Run from the repository root with python -m streamlit run app/streamlit_app.py."""

import hashlib
import os
import re
import sys
from http.client import HTTPException
from inspect import signature
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from urllib.error import HTTPError

import streamlit as st

# The Streamlit launcher adds app/ to the import path. The shared packages live one level up.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
# Streamlit hot-reloads only modules under app/ or on PYTHONPATH: list the root so edits to
# rag/, scripts/ and evaluation/ are re-imported on the next rerun instead of served stale.
if PROJECT_ROOT not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [PROJECT_ROOT, os.environ.get("PYTHONPATH")]))

from rag import pipeline
from rag.chunking import write_filing
from rag.extraction import ChatModel
from rag.factsheet import fact_sheet, fact_sheet_markdown
from rag.retrieval import DEFAULT_TOP_K, get_retriever
from scripts.download_filings import SecClient, download_filing_html, filing_url

METHODS = ("bm25", "dense", "bge", "hybrid", "none")
# Shown in the UI; "none" is the rule-based baseline in rag/baseline.py (no retriever, no LLM).
METHOD_LABELS = {"none": "baseline (regex, no LLM)"}


def method_label(method):
    return METHOD_LABELS.get(method, method)


@st.cache_resource
def load_model():
    return ChatModel()


@st.cache_resource(max_entries=32)
def load_bm25(chunks_path):
    return get_retriever(chunks_path)


def ask(path, question, method, vote=False):
    """Answer with the pipeline; returns its result (with "votes" when voting ran)."""
    options = {"chunks_dir": path.parent}
    if "retriever" in signature(pipeline.answer_question).parameters:
        options["retriever"] = method
    if method == "bm25":
        hits = load_bm25(path).search(question, DEFAULT_TOP_K)
        options["chunk_ids"] = [hit["chunk_id"] for hit in hits]
    if method != "none":
        options["llm"] = load_model()
        if vote:
            options["vote"] = True
    return pipeline.answer_question(path.stem, question, **options)


def save_upload(upload, directory):
    name = PureWindowsPath(upload.name)
    if name.suffix.lower() != ".htm":
        raise ValueError("Choose a filing with an .htm extension.")
    return save_filing(name.name, upload.getbuffer(), directory)


def save_filing(filename, content, directory):
    name = PureWindowsPath(filename)
    filing_id = re.sub(r"[^A-Za-z0-9_-]+", "-", name.stem).strip("-_")[:80] or "filing"
    if PureWindowsPath(filing_id).is_reserved():
        filing_id = "filing-" + filing_id
    version = hashlib.sha256(content).hexdigest()
    folder = Path(directory) / version
    output = folder / f"{filing_id}.jsonl"
    if not output.exists():
        folder.mkdir(parents=True, exist_ok=True)
        source = output.with_suffix(".htm")
        source.write_bytes(content)
        write_filing(source, filing_id, output)
    return output


def session_directory():
    if "upload_directory" not in st.session_state:
        st.session_state.upload_directory = TemporaryDirectory(prefix="earnings-rag-")
    return st.session_state.upload_directory.name


def select_import(path):
    if path not in st.session_state.uploads:
        st.session_state.uploads.append(path)
    st.session_state.selected_filing = path


def select_upload():
    state = st.session_state
    state.pop("upload_error", None)
    if state.upload is None:
        return
    try:
        path = save_upload(state.upload, session_directory())
    except (OSError, ValueError) as exc:
        state.upload_error = f"Could not import this filing. {exc}"
        return
    select_import(path)


def sec_user_agent():
    try:
        agent = st.secrets.get("SEC_USER_AGENT")
    except FileNotFoundError:
        agent = None
    agent = agent or os.environ.get("SEC_USER_AGENT")
    if not isinstance(agent, str) or not agent.strip():
        raise ValueError("Set SEC_USER_AGENT in Streamlit secrets or your environment to your name and contact email.")
    if not agent.isascii() or not agent.isprintable():
        raise ValueError("Use a single line of ASCII text for SEC_USER_AGENT.")
    return agent.strip()


def sec_import_form():
    with st.form("sec_import"):
        address = st.text_input("SEC filing URL", help="Paste an EDGAR document, inline viewer, or 10-Q/10-K filing index URL.")
        submitted = st.form_submit_button("Import from SEC")
    if not submitted:
        return
    try:
        url = filing_url(address)
        imports = st.session_state.setdefault("sec_imports", {})
        if url not in imports:
            client = SecClient(sec_user_agent(), follow_redirects=False)
            with st.spinner("Importing SEC filing…"):
                filename, content = download_filing_html(client, url)
                imports[url] = save_filing(filename, content, session_directory())
        select_import(imports[url])
    except HTTPError as exc:
        message = f"SEC returned HTTP {exc.code}."
        if exc.code in (403, 429):
            message += " Check SEC_USER_AGENT and try again later."
        st.error(message)
    except (OSError, HTTPException, ValueError) as exc:
        st.error(f"Could not import the SEC filing. {exc}")


def filing_label(path):
    if path.parent == pipeline.CHUNKS_DIR:
        return path.stem
    return f"{path.stem} (import {path.parent.name[:8]})"


def shown_value(answer):
    value = answer.get("value_shown")
    return f"{answer['value']} {answer['unit']}" if value is None else value


def run_summary(answer):
    if answer["status"] == "check_by_hand":
        return f"check by hand: {answer.get('reason') or 'no reason given'}"
    return f"{shown_value(answer)} from {answer['chunk_id']}"


def show_votes(votes):
    with st.expander("Agreement voting runs"):
        for label, run in zip(("Run 1", "Run 2 (chunks reversed)"), votes):
            st.text(f"{label}: {run_summary(run)}")


def show_turn(turn):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        caption = method_label(turn["retriever"])
        if turn.get("vote"):
            caption += " · agreement voting"
        st.caption(caption)
        if "error" in turn:
            st.error(turn["error"])
            return
        answer = turn["answer"]
        if answer["status"] == "check_by_hand":
            st.badge("Check by hand", icon=":material/front_hand:", color="orange")
            reason = (answer.get("reason") or "No reason given.").strip()
            st.warning(reason[:1].upper() + reason[1:])
            if turn.get("votes"):
                show_votes(turn["votes"])
            return
        st.metric("Reported value", shown_value(answer))
        st.text(answer["period"])
        st.caption("Quoted evidence")
        st.text(answer["evidence"])
        with st.expander("Source chunk"):
            st.code(answer["chunk_id"], language=None)
        if turn.get("votes"):
            show_votes(turn["votes"])


def main():
    st.set_page_config(page_title="Filing explorer", layout="wide")
    st.html("<style>[data-testid='stMainBlockContainer']"
            "{padding: 2rem 2rem 3rem; max-width: 1200px; margin: 0 auto;}</style>")
    try:
        for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
            if key in st.secrets:
                os.environ[key] = st.secrets[key]
    except FileNotFoundError:
        pass  # Local runs can use environment variables without a secrets file.
    st.title("Filing explorer")
    state = st.session_state
    state.setdefault("uploads", [])
    state.setdefault("histories", {})
    state.setdefault("fact_sheets", {})

    with st.sidebar:
        st.file_uploader("Upload a filing", type=["htm"], key="upload", on_change=select_upload)
        if "upload_error" in state:
            st.error(state.upload_error)
        sec_import_form()
        paths = sorted(pipeline.CHUNKS_DIR.glob("*.jsonl")) + state.uploads
        path = st.selectbox("Filing", paths, format_func=filing_label, key="selected_filing")
        supports_methods = "retriever" in signature(pipeline.answer_question).parameters
        method = st.selectbox(
            "Retriever", METHODS, index=METHODS.index("hybrid"),
            format_func=lambda m: method_label(m) if m == "bm25" or supports_methods else f"{method_label(m)} (pending)",
        )
        available = method == "bm25" or supports_methods
        if not available:
            st.info("This retriever is pending pipeline integration. Choose bm25 to continue.")
        vote = st.toggle(
            "Agreement voting", key="agreement_voting", disabled=method == "none",
            help="Ask the model twice (chunks reversed the second time) and answer only if both runs "
                 "agree; otherwise check by hand. Doubles LLM calls. Applies to chat questions, "
                 "not the fact sheet or the baseline.",
        ) and method != "none"

    if path is None:
        st.info("Upload an .htm filing or import one from SEC EDGAR to get started.")
        return
    st.subheader(path.stem)
    sheet_key = (path, method)
    if st.button("Generate fact sheet", help="Generate a quarterly fact sheet. Select the baseline to run without an LLM."):
        try:
            with st.spinner("Generating fact sheet…"):
                sheet = fact_sheet(path.stem, retriever=method, chunks_dir=path.parent,
                                   llm=None if method == "none" else load_model())
                state.fact_sheets[sheet_key] = sheet, fact_sheet_markdown(sheet)
        except (OSError, HTTPException, RuntimeError, ValueError, ImportError) as exc:
            st.error(f"Could not generate the fact sheet. {exc}")
    if sheet_key in state.fact_sheets:
        _, markdown = state.fact_sheets[sheet_key]
        with st.container(border=True):
            st.markdown(markdown)
        st.download_button("Download Markdown", markdown, f"{path.stem}-{method}.md",
                           mime="text/markdown")

    history = state.histories.setdefault(path, [])
    for turn in history:
        show_turn(turn)
    question = st.chat_input("Ask about this filing", disabled=not available)
    if question and question.strip() and available:
        turn = {"question": question.strip(), "retriever": method, "vote": vote}
        try:
            with st.spinner("Checking the filing…"):
                result = ask(path, turn["question"], method, vote)
                turn["answer"] = result["answer"]
                if "votes" in result:
                    turn["votes"] = result["votes"]
        except (OSError, HTTPException, RuntimeError, ValueError) as exc:
            turn["error"] = f"Could not answer the question. {exc}"
        history.append(turn)
        show_turn(turn)


if __name__ == "__main__":
    main()
