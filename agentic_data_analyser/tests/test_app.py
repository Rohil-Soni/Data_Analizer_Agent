"""Smoke tests for the Streamlit app using Streamlit's built-in AppTest harness."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from agent_helpers import Q3_ARGS, ScriptedLLM, finish, triage_json, turn

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app(llm=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=90)
    if llm is not None:
        at.session_state["llm_override"] = llm
    return at.run()


def _loaded_app(llm=None) -> AppTest:
    at = _app(llm)
    at.sidebar.button[0].click().run()
    assert not at.exception
    return at


def test_app_starts_without_data():
    at = _app()
    assert not at.exception
    assert any("Upload a CSV" in i.value for i in at.info)
    assert [t.label for t in at.tabs][:3] == ["Chat", "Data", "Tools"]


def test_sample_dataset_loads_and_previews():
    at = _loaded_app()
    rows = next(m for m in at.metric if m.label == "Rows")
    assert int(rows.value.replace(",", "")) > 3000
    assert at.sidebar.selectbox[0].options == ["Sales", "ReadMe"]


def test_profile_and_quality_tabs():
    at = _loaded_app()
    labels = [t.label for t in at.tabs]
    assert "Preview" in labels and "Profile" in labels
    assert any(label.startswith("Data quality") for label in labels)
    dupes = next(m for m in at.metric if m.label == "Duplicate rows")
    assert dupes.value == "3"
    assert any("duplicate" in w.value for w in at.warning)
    col_select = next(s for s in at.selectbox if s.key == "profile_column")
    for col in ("revenue", "region", "order_date", "order_id"):
        col_select.select(col).run()
        assert not at.exception


def test_switching_sheet():
    at = _loaded_app()
    at.sidebar.selectbox[0].select("ReadMe").run()
    assert not at.exception
    assert any("ReadMe" in s.value for s in at.subheader)


# ---------------------------------------------------------------- Tools tab


def test_tools_tab_runs_aggregate_and_chart():
    at = _loaded_app()
    at.selectbox(key="tool_name").select("aggregate").run()
    at.selectbox(key="tool_aggregate_metrics_col_0").select("revenue").run()
    at.multiselect(key="tool_aggregate_group_by").select("region").run()
    at.button(key="run_tool").click().run()
    assert not at.exception
    assert any("Saved as" in s.value for s in at.success)

    at.selectbox(key="tool_name").select("create_chart").run()
    at.selectbox(key="tool_create_chart_chart_type").select("bar").run()
    at.selectbox(key="tool_create_chart_x").select("region").run()
    at.selectbox(key="tool_create_chart_y").select("revenue").run()
    at.button(key="run_tool").click().run()
    assert not at.exception
    assert any("bar chart" in s.value for s in at.success)


# ---------------------------------------------------------------- Chat tab (FakeLLM)

COMPOSED = {
    "headline": "Revenue fell 18.8% from 469,167.62 in 2025Q2 to 380,892.11 in 2025Q3.",
    "answer": "The drop was mainly driven by Electronics, which fell by 94,418.36.",
    "key_findings": [{"text": "Furniture rose by 9,434.58.", "evidence": ["r1"]}],
    "charts": ["r2"], "tables": ["r1"], "caveats": [], "follow_up_questions": ["What happened in Q4?"],
}


def q3_llm():
    return ScriptedLLM(
        triage=[triage_json(intent="drivers", plan=["compare_periods", "create_chart"])],
        loop=[
            turn(("compare_periods", {**Q3_ARGS, "by": ["product_category"]})),
            turn(("create_chart", {"dataset": "df_1", "chart_type": "bar", "x": "product_category", "y": "change"})),
            finish("r1", "r2"),
        ],
        compose=[COMPOSED],
    )


def test_chat_question_gives_verified_answer_with_chart():
    at = _loaded_app(q3_llm())
    at.chat_input(key="chat_input").set_value("Why did sales drop in Q3?").run()
    assert not at.exception
    assert any("Revenue fell 18.8%" in m.value for m in at.markdown)
    assert len(at.get("plotly_chart")) >= 1
    assert any("numbers verified against tool outputs" in s.value for s in at.success)
    assert any(e.label == "How I got this" for e in at.expander)


def test_off_topic_question_is_refused():
    llm = ScriptedLLM(triage=[triage_json(in_scope=False, reason="Poems are not data analysis.")])
    at = _loaded_app(llm)
    at.chat_input(key="chat_input").set_value("write a poem about sales").run()
    assert not at.exception
    assert any("I can only analyse the dataset you've loaded" in m.value for m in at.markdown)


def test_suggested_question_button_runs():
    llm = ScriptedLLM(
        triage=[triage_json(intent="anomaly", plan=["data_quality_report"])],
        loop=[turn(("data_quality_report", {})), finish("r1")],
        compose=[{"headline": "There are 3 exact duplicate rows and 63 missing discount values.",
                  "answer": "", "key_findings": [], "charts": [], "tables": [], "caveats": [],
                  "follow_up_questions": []}],
    )
    at = _loaded_app(llm)
    button = next(b for b in at.button if b.label == "Are there any unusual values or data-quality problems?")
    button.click().run()
    assert not at.exception
    assert any("3 exact duplicate rows" in m.value for m in at.markdown)
    assert llm.calls == ["triage", "loop", "loop", "compose"]
