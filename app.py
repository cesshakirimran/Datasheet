"""End-user interface (Section 4.3.4): ask a question, get the final response of the hallucination-aware pipeline,
the source help-centre articles and the composite confidence score (optionally its four indicators).

Run:  streamlit run app.py                       (thesis configuration, needs Ollama + the index)
      streamlit run app.py -- --config config.offline.yaml

Evaluation procedures (baseline comparison, annotation, RQ analysis) are deliberately not part of this interface.
"""
from __future__ import annotations

import argparse
import sys

import streamlit as st

from harag.config import load_settings
from harag.confidence import INDICATOR_NAMES

GROUP_TEXT = {"high": ("High", "#1e7b34"), "medium": ("Medium", "#9a6700"), "low": ("Low", "#b42318")}


def _config_path() -> str:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--config", default="config.yaml")
    return ap.parse_known_args(sys.argv[1:])[0].config


@st.cache_resource(show_spinner="Loading models and index ...")
def get_system(config: str):
    from harag.pipeline import HallucinationAwareRAG

    return HallucinationAwareRAG(load_settings(config))


def main() -> None:
    st.set_page_config(page_title="Help Center assistant", page_icon=":mag:", layout="centered")
    config = _config_path()
    st.title("Help Center assistant")
    st.caption("Answers are generated only from the Help Center articles, checked claim by claim against them, "
               "and shown with a confidence score.")
    with st.sidebar:
        st.subheader("Display")
        show_indicators = st.toggle("Show confidence indicators", value=False)
        show_passages = st.toggle("Show retrieved passages", value=False)
        st.divider()
        st.caption(f"Configuration: `{config}`")

    try:
        rag = get_system(config)
    except Exception as exc:  # noqa: BLE001
        st.error(f"The system could not start: {exc}")
        st.info("Check that the index exists (`python -m harag ingest`) and that Ollama is running "
                "(`python -m harag check`).")
        return

    with st.form("ask"):
        question = st.text_input("Your question", placeholder="e.g. How do I export records from Web of Science?")
        submitted = st.form_submit_button("Ask", type="primary")
    if not (submitted and question.strip()):
        return

    with st.spinner("Retrieving, answering and verifying ..."):
        try:
            res = rag.answer(question.strip())
        except Exception as exc:  # noqa: BLE001
            st.error(f"Something went wrong: {exc}")
            return

    st.subheader("Answer")
    st.markdown(res["response"])

    conf = res["confidence"]
    c = conf.get("C")
    if c is None:
        st.warning("The confidence score could not be computed for this answer.")
    else:
        label, color = GROUP_TEXT.get(conf.get("group"), ("", "#444"))
        st.markdown(f"**Confidence:** <span style='color:{color};font-weight:600'>{c:.2f} ({label})</span>",
                    unsafe_allow_html=True)
        st.progress(min(max(c, 0.0), 1.0))
        st.caption("An indicator of estimated reliability (0-1), not a probability. "
                   "Check the source articles for important decisions.")
    if show_indicators:
        cols = st.columns(4)
        for col, key in zip(cols, ("RR", "SS", "F", "AR")):
            v = conf.get(key)
            col.metric(INDICATOR_NAMES[key], "n/a" if v is None else f"{v:.2f}")

    st.subheader("Sources")
    for i, s in enumerate(res["sources"], start=1):
        st.markdown(f"{i}. [{s['title']}]({s['url']})" if s.get("url") else f"{i}. {s['title']}")

    if show_passages:
        with st.expander("Retrieved passages"):
            for i, h in enumerate(res["retrieved"], start=1):
                st.markdown(f"**[{i}] {h['title']}** (similarity {h['similarity']:.2f})")
                st.text(h["text"])
    st.caption(f"Answered in {res['latency_s']:.1f} s"
               + (" - the first answer contained unsupported information and was revised." if res["repaired"] else ""))


main()
