"""Internal demo UI over the namecheck API (replaces the legacy prototype).

Run:  streamlit run ui/streamlit_app.py
(needs `pip install streamlit`; loads the built artifacts once per session)
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

st.set_page_config(page_title="MTS", page_icon="™", layout="wide")


@st.cache_resource
def load_checker():
    from namecheck import NamingChecker

    return NamingChecker.load(
        Path(__file__).resolve().parents[1] / "configs/default.yaml"
    )


nc = load_checker()

tab_search, tab_compare = st.tabs(["Поиск по базе (топ-200)", "Парное сравнение"])

with tab_search:
    col1, col2, col3 = st.columns([3, 2, 1])
    query = col1.text_input("Нейминг", value="Арклайн")
    mktu_raw = col2.text_input("Классы МКТУ (через запятую, пусто = все)", value="")
    top_n = col3.number_input("Топ-N", 10, 200, 50, step=10)
    if st.button("Проверить", type="primary") and query.strip():
        mktu = [
            int(x) for x in mktu_raw.replace(";", ",").split(",") if x.strip().isdigit()
        ] or None
        with st.spinner("Поиск..."):
            hits = nc.search(query, mktu=mktu, top_n=int(top_n))
        st.caption(f"{len(hits)} результатов")
        for h in hits:
            pct = h.score_pct
            color = "🔴" if pct >= 80 else "🟡" if pct >= 60 else "⚪"
            b = h.breakdown
            with st.container():
                c1, c2, c3 = st.columns([1, 5, 4])
                c1.markdown(f"### {color} {pct:.0f}%")
                reg = h.registration_number or f"заявка {h.application_number}"
                cert = (
                    f" — [свидетельство]({h.certificate_link})"
                    if h.certificate_link
                    else ""
                )
                c2.markdown(
                    f"**{h.name}**  \n"
                    f"алиас `{h.matched_alias}` — №{reg} — классы {h.classes}{cert}"
                )
                c3.markdown(
                    f"текст `{b['string']:.2f}` фонетика `{b['phonetic']:.2f}` "
                    f"семантика `{b['semantic']:.2f}` вхождение `{b['containment']:.2f}`"
                )
                st.divider()

with tab_compare:
    c1, c2 = st.columns(2)
    a = c1.text_input("Нейминг A", value="PROBI")
    b = c2.text_input("Наименование B", value="PROBIMAX")
    if st.button("Сравнить", type="primary") and a.strip() and b.strip():
        res = nc.compare(a, b)
        st.metric("Процент сходства", f"{res.score_pct:.1f}%")
        cols = st.columns(4)
        names = {
            "string": "текст",
            "phonetic": "фонетика",
            "semantic": "семантика",
            "containment": "вхождение",
        }
        for col, (k, label) in zip(cols, names.items()):
            col.metric(label, f"{res.breakdown.get(k, 0):.3f}")
