"""Streamlit entry point.  Run:  streamlit run app.py

Tabs: Chat (ask questions, see live steps and verified answers), Data (preview, profile,
data quality) and Tools (run any analysis tool by hand).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from analyser.agent import Agent
from analyser.agent.texts import NO_DATASET, suggested_questions
from analyser.config import SAMPLE_DATASET, Settings, get_settings
from analyser.ingestion import IngestionError, LoadResult, load_file, load_path
from analyser.profiling import (
    BOOLEAN,
    CATEGORICAL,
    DATETIME,
    NUMERIC,
    DatasetProfile,
    describe_column,
    profile_dataframe,
)
from analyser.session import Session
from analyser.ui.chat import render_answer, run_with_status, suggestion_buttons
from analyser.ui.report import build_report
from analyser.ui.tool_form import runnable_tools, show_result, tool_form

st.set_page_config(page_title="Agentic Data Analyser", page_icon="📊", layout="wide")
BASE_SETTINGS = get_settings()
FILE_TYPES = ["csv", "xlsx", "xlsm", "parquet"]
SETUP_DOC = "docs/FREELLMAPI_SETUP.md"


def settings() -> Settings:
    """Base settings plus the sidebar overrides (model, max steps)."""
    overrides = {}
    if st.session_state.get("model_override"):
        overrides["llm_model"] = st.session_state.model_override.strip()
    if st.session_state.get("max_steps_override"):
        overrides["agent_max_steps"] = int(st.session_state.max_steps_override)
    return BASE_SETTINGS.with_overrides(**overrides) if overrides else BASE_SETTINGS


# ---------------------------------------------------------------- data loading


@st.cache_data(show_spinner="Loading data…", max_entries=5)
def _load(data: bytes, name: str, sheet: str | None, max_bytes: int) -> LoadResult:
    return load_file(data, name, sheet_name=sheet, max_bytes=max_bytes)


@st.cache_data(show_spinner="Loading data from disk…", max_entries=5)
def _load_path(path: str, mtime: float, sheet: str | None, max_bytes: int, cache_dir: str) -> LoadResult:
    return load_path(path, sheet_name=sheet, max_bytes=max_bytes, cache_dir=cache_dir)


@st.cache_data(show_spinner="Profiling data…", max_entries=5)
def _profile(df: pd.DataFrame, source_name: str) -> tuple[DatasetProfile, float]:
    started = time.perf_counter()
    profile = profile_dataframe(df, source_name)
    return profile, time.perf_counter() - started


def _set_source(source: dict) -> None:
    st.session_state.source = source
    st.session_state.sheet = None


def _on_upload() -> None:
    f = st.session_state.get("uploader")
    if f is not None:
        _set_source({"kind": "bytes", "name": f.name, "data": f.getvalue()})


def _use_sample() -> None:
    _set_source({"kind": "bytes", "name": SAMPLE_DATASET.name, "data": SAMPLE_DATASET.read_bytes()})


def _open_path() -> None:
    raw = (st.session_state.get("path_input") or "").strip()
    if raw:
        _set_source({"kind": "path", "path": raw, "name": Path(raw).name})


def _new_chat() -> None:
    st.session_state.messages = []
    st.session_state.session_key = None  # a fresh Session is built on the next run


def llm_status() -> tuple[bool, str]:
    override = st.session_state.get("llm_override")
    if override is not None:
        return True, f"Connected · {getattr(override, 'model', 'test model')}"
    cfg = settings()
    cache_key = (cfg.llm_base_url, cfg.llm_model)
    cached = st.session_state.get("llm_status")
    if cached and cached[0] == cache_key:
        return cached[1]
    from analyser.llm.client import LLMClient, LLMError

    try:
        models = LLMClient(cfg.with_overrides(llm_max_retries=0, llm_timeout_s=3)).list_models()
        status = (True, f"Connected · model {cfg.llm_model} ({len(models)} available)")
    except LLMError:
        status = (False, "Not reachable")
    st.session_state.llm_status = (cache_key, status)
    return status


def sidebar(result: LoadResult | None, profile: DatasetProfile | None, profile_s: float | None) -> None:
    with st.sidebar:
        st.header("Data")
        if result is not None and profile is not None:
            size_mb = (result.file_bytes or 0) / 1_048_576
            st.markdown(
                f"**{source_label(result)}**  \n{profile.n_rows:,} rows × {profile.n_cols} columns · "
                f"{size_mb:,.1f} MB  \n{len(profile.issues)} quality issue(s) · loaded in {result.load_seconds:.1f} s"
                + (f" · profiled in {profile_s:.1f} s" if profile_s is not None else "")
            )
        st.button("Use sample sales dataset", on_click=_use_sample, disabled=not SAMPLE_DATASET.exists())
        st.file_uploader(
            "Upload a CSV, Excel or Parquet file",
            type=FILE_TYPES,
            key="uploader",
            on_change=_on_upload,
            help=f"Up to {BASE_SETTINGS.max_upload_mb} MB. For bigger files use 'Open a file by path'.",
        )
        st.text_input("Open a file by path", key="path_input", placeholder="/home/me/data/big_sales.csv",
                      help="Reads straight from disk: no upload limit and no second copy in memory.")
        st.button("Open", on_click=_open_path, key="open_path")
        st.divider()
        ok, text = llm_status()
        if ok:
            st.success(text, icon="🟢")
        else:
            st.error(f"{text} — see `{SETUP_DOC}`", icon="🔴")
        with st.expander("Settings"):
            st.text_input("Model", value=BASE_SETTINGS.llm_model, key="model_override")
            st.number_input("Max tool steps", min_value=1, max_value=20, value=BASE_SETTINGS.agent_max_steps,
                            key="max_steps_override")
        st.button("New chat", on_click=_new_chat, key="new_chat")


def current_dataset() -> LoadResult | None:
    source = st.session_state.get("source")
    if not source:
        return None
    cfg = settings()
    try:
        if source.get("kind") == "path":
            path = Path(source["path"]).expanduser()
            mtime = path.stat().st_mtime if path.exists() else 0.0
            result = _load_path(str(path), mtime, st.session_state.get("sheet"), cfg.max_upload_bytes,
                                str(cfg.cache_dir))
        else:
            result = _load(source["data"], source["name"], st.session_state.get("sheet"), cfg.max_upload_bytes)
    except IngestionError as exc:
        st.error(f"Could not load **{source['name']}**: {exc}")
        return None
    if len(result.sheet_names) > 1:
        chosen = st.sidebar.selectbox(
            "Sheet", result.sheet_names, index=result.sheet_names.index(result.sheet_name)
        )
        if chosen != result.sheet_name:
            st.session_state.sheet = chosen
            st.rerun()
    st.session_state.dataset = result
    return result


def source_label(result: LoadResult) -> str:
    return result.source_name + (f" › {result.sheet_name}" if result.sheet_name else "")


def ensure_session(result: LoadResult, profile: DatasetProfile) -> Session:
    source = st.session_state.source
    ident = source.get("path") or f"{source['name']}:{len(source.get('data') or b'')}"
    key = (ident, result.sheet_name)
    if st.session_state.get("session_key") != key or st.session_state.get("session") is None:
        if st.session_state.get("session_key") is not None and st.session_state.get("session_key") != key:
            st.session_state.messages = []
        st.session_state.session = Session.from_load_result(result, settings=settings(), profile=profile)
        st.session_state.session_key = key
    return st.session_state.session


# ---------------------------------------------------------------- views


def show_overview(result: LoadResult, profile: DatasetProfile) -> None:
    st.subheader(source_label(result))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{profile.n_rows:,}")
    c2.metric("Columns", profile.n_cols)
    c3.metric("Missing cells", f"{sum(c.missing for c in profile.columns):,}")
    c4.metric("Duplicate rows", f"{profile.duplicate_rows:,}")
    for note in result.warnings:
        st.info(note, icon="ℹ️")


def show_preview(df: pd.DataFrame) -> None:
    st.dataframe(df.head(200), width="stretch", hide_index=True)
    if len(df) > 200:
        st.caption(f"Showing the first 200 of {len(df):,} rows.")


def show_profile(df: pd.DataFrame, profile: DatasetProfile) -> None:
    table = pd.DataFrame(
        {
            "column": [c.name for c in profile.columns],
            "role": [c.role for c in profile.columns],
            "dtype": [c.dtype for c in profile.columns],
            "missing %": [c.missing_pct for c in profile.columns],
            "unique": [c.unique for c in profile.columns],
            "summary": [describe_column(c, 3).split("] ", 1)[-1] for c in profile.columns],
        }
    )
    st.dataframe(table, width="stretch", hide_index=True)

    st.markdown("##### Column detail")
    names = [c.name for c in profile.columns]
    numeric = profile.columns_by_role(NUMERIC)
    default = names.index(numeric[-1]) if numeric else 0
    name = st.selectbox("Column", names, index=default, key="profile_column")
    col = profile.column(name)
    left, right = st.columns([1, 2])
    with left:
        st.json(col.stats or {"note": "no statistics for this column"}, expanded=True)
    with right:
        chart = column_chart_data(df[name], col.role)
        if chart is not None:
            st.bar_chart(chart, x="bucket", y="count", height=320)

    with st.expander("What the LLM will see about this dataset"):
        st.code(profile.llm_context(), language="text")


def column_chart_data(s: pd.Series, role: str) -> pd.DataFrame | None:
    s = s.dropna()
    if s.empty:
        return None
    if role == NUMERIC:
        counts, edges = np.histogram(s.astype("float64"), bins=min(30, max(5, s.nunique())))
        labels = [f"{edges[i]:,.4g}–{edges[i + 1]:,.4g}" for i in range(len(counts))]
        return pd.DataFrame({"bucket": pd.Categorical(labels, categories=labels, ordered=True), "count": counts})
    if role in (CATEGORICAL, BOOLEAN):
        vc = s.astype(str).value_counts().head(20)
        return pd.DataFrame({"bucket": vc.index, "count": vc.values})
    if role == DATETIME:
        freq = "D" if (s.max() - s.min()).days <= 62 else "MS"
        vc = s.dt.to_period("D" if freq == "D" else "M").value_counts().sort_index()
        return pd.DataFrame({"bucket": vc.index.astype(str), "count": vc.values})
    return None


def show_quality(profile: DatasetProfile) -> None:
    if not profile.issues:
        st.success("No data-quality issues found.")
        return
    for issue in profile.issues:
        (st.warning if issue.severity == "warning" else st.info)(issue.message)


def show_data_tab(result: LoadResult, profile: DatasetProfile, profile_s: float) -> None:
    show_overview(result, profile)
    st.caption(f"Profiled in {profile_s:.2f} s.")
    preview, prof, quality = st.tabs(["Preview", "Profile", f"Data quality ({len(profile.issues)})"])
    with preview:
        show_preview(result.df)
    with prof:
        show_profile(result.df, profile)
    with quality:
        show_quality(profile)


# ---------------------------------------------------------------- chat


def _chat_value(value) -> tuple[str, list]:
    """st.chat_input returns a str, or (with accept_file) an object with .text and .files."""
    if value is None:
        return "", []
    if isinstance(value, str):
        return value.strip(), []
    text = getattr(value, "text", None)
    files = getattr(value, "files", None)
    if text is None and isinstance(value, dict):
        text, files = value.get("text"), value.get("files")
    return (text or "").strip(), list(files or [])


def get_llm():
    override = st.session_state.get("llm_override")
    if override is not None:
        return override
    from analyser.llm.client import LLMClient

    return LLMClient(settings())


def show_chat_tab(session: Session | None, profile: DatasetProfile | None) -> None:
    messages = st.session_state.setdefault("messages", [])
    if session is None:
        st.info(NO_DATASET)
    elif not messages:
        with st.chat_message("assistant"):
            st.markdown(
                f"👋 I'm ready to analyse **{session.source_name}** ({profile.n_rows:,} rows). Ask a question in "
                "plain English — I plan the analysis, Python computes every number, and I check the numbers "
                "before answering. Try one of these:"
            )
            suggestion_buttons(suggested_questions(profile), "welcome")

    for i, m in enumerate(messages):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                if m.get("status"):
                    st.caption(m["status"])
                render_answer(m["answer"], m.get("session"), key=f"msg{i}")

    if messages:
        st.download_button(
            "Download report (Markdown)",
            build_report(messages, session.source_name if session else "dataset"),
            file_name="analysis_report.md",
            mime="text/markdown",
            key="download_report",
        )


def handle_input(value) -> bool:
    """Process a chat message (and attached file). Returns True when a question should run."""
    text, files = _chat_value(value)
    if files:
        f = files[0]
        _set_source({"kind": "bytes", "name": f.name, "data": f.getvalue()})
        st.session_state.session_key = None
    if text:
        st.session_state.pending_question = text
    return bool(text or files)


def run_pending(session: Session) -> None:
    question = st.session_state.pop("pending_question", None)
    if not question:
        return
    messages = st.session_state.setdefault("messages", [])
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        agent = Agent(settings(), llm=get_llm())
        answer = run_with_status(agent.run(question, session))
        if answer is None:
            st.error("Something went wrong while analysing.")
            return
        render_answer(answer, session, key=f"msg{len(messages)}")
    from analyser.ui.events import done_label

    status = done_label(answer.stats) if answer.kind == "answer" else None
    messages.append({"role": "assistant", "answer": answer, "session": session, "status": status})


# ---------------------------------------------------------------- tools tab


def show_tools_tab(session: Session) -> None:
    st.markdown("Run any analysis tool by hand — the same tools the agent uses, on the same data.")
    tools = runnable_tools()
    name = st.selectbox("Tool", tools, index=tools.index("aggregate"), key="tool_name",
                        format_func=lambda n: n.replace("_", " "))
    from analyser.tools.registry import TOOLS

    st.caption(TOOLS[name].description)
    args = tool_form(name, session)
    if st.button("Run tool", key="run_tool", type="primary"):
        st.session_state.tool_result = session.run_tool(name, args)
    result = st.session_state.get("tool_result")
    if result is not None:
        show_result(result, key=f"toolres_{result.result_id}")


# ---------------------------------------------------------------- main


def main() -> None:
    st.title("📊 Agentic Data Analyser")
    st.caption("Upload a dataset and ask questions in plain English. The LLM plans, Python calculates, "
               "and every number is checked before you see it.")
    st.session_state.setdefault("messages", [])
    result = current_dataset()
    profile = profile_s = None
    if result is not None:
        profile, profile_s = _profile(result.df, source_label(result))
        st.session_state.profile = profile
    sidebar(result, profile, profile_s)
    session = ensure_session(result, profile) if result is not None else None

    chat_tab, data_tab, tools_tab = st.tabs(["Chat", "Data", "Tools"])
    with chat_tab:
        show_chat_tab(session, profile)
        value = st.chat_input("Ask about your data…", accept_file=True, file_type=FILE_TYPES, key="chat_input")
        if value is not None and handle_input(value):
            if _chat_value(value)[1]:
                st.rerun()  # load the attached file first; the question stays pending
        if session is not None and st.session_state.get("pending_question"):
            run_pending(session)
    with data_tab:
        if result is None:
            st.info("Upload a CSV/XLSX/Parquet file or load the sample sales dataset from the sidebar to begin.")
        else:
            show_data_tab(result, profile, profile_s)
    with tools_tab:
        if session is None:
            st.info("Load a dataset first.")
        else:
            show_tools_tab(session)


main()
