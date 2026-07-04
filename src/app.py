# -*- coding: utf-8 -*-
"""
«Фабрика гипотез» — Streamlit UI.

Запуск:  streamlit run app.py
Требует рядом: tailings_parser.py, diagnostics.py, retriever.py,
hypothesis_engine.py, prompts.py, llm_client.py, export_docx.py,
data/kb_chunks.jsonl (или укажите путь в сайдбаре).
"""
from __future__ import annotations

import json
import os
import tempfile

import pandas as pd
import streamlit as st

from tailings_parser import parse_tailings_xlsx
from diagnostics import diagnose
from retriever import load_chunks, HybridRetriever
from hypothesis_engine import HypothesisEngine
from llm_client import MockLLM, OpenAICompatClient, AnthropicClient
from export_docx import export_docx, export_csv, export_tasks_json

st.set_page_config(page_title="Фабрика гипотез", page_icon="🏭", layout="wide")

KB_DEFAULT = os.path.join(os.path.dirname(__file__), "..", "data", "kb_chunks.jsonl")


# ----------------------------- кэш ресурсов --------------------------------

@st.cache_resource(show_spinner="Индексирую базу знаний…")
def get_retriever(kb_path: str, use_dense: bool) -> HybridRetriever:
    return HybridRetriever(load_chunks(kb_path), use_dense=use_dense)


def get_llm(backend: str, base_url: str, model: str, temp: float):
    if backend == "Локальная (vLLM/Ollama)":
        return OpenAICompatClient(base_url=base_url, model=model, temperature=temp)
    if backend == "Anthropic API":
        return AnthropicClient(model=model or "claude-sonnet-4-6")
    return MockLLM()


# ----------------------------- сайдбар -------------------------------------

with st.sidebar:
    st.title("🏭 Фабрика гипотез")
    st.caption("Норникель AI Science Hack")

    backend = st.selectbox("LLM-бэкенд", ["Локальная (vLLM/Ollama)",
                                          "Anthropic API", "Мок (демо механики)"])
    base_url = st.text_input("Base URL", "http://localhost:8000/v1")
    model = st.text_input("Модель", "Qwen/Qwen2.5-14B-Instruct-AWQ")
    temp = st.slider("Температура", 0.0, 1.0, 0.4, 0.05)

    st.divider()
    st.subheader("⚖️ Веса ранжирования")
    w_imp = st.slider("Эффект", 0.0, 1.0, 0.35, 0.05)
    w_fea = st.slider("Реализуемость", 0.0, 1.0, 0.30, 0.05)
    w_nov = st.slider("Новизна", 0.0, 1.0, 0.20, 0.05)
    w_rsk = st.slider("Штраф за риск", 0.0, 1.0, 0.15, 0.05)

    st.divider()
    n_hyp = st.slider("Число гипотез", 4, 20, 10)
    n_road = st.slider("Дорожные карты (топ-N)", 0, 5, 0)
    use_dense = st.checkbox("Dense-эмбеддинги (GPU)", False)
    kb_path = st.text_input("База знаний (JSONL)", KB_DEFAULT)
    constraints = st.text_area("Ограничения заказчика",
                               placeholder="бюджет, запреты, доступное оборудование…")

    st.divider()
    st.subheader("🏭 Контекст фабрики")
    st.caption("Схемы флотации/регламенты (PNG) → текст: vision_describe.py")
    pc_dir = os.path.join(os.path.dirname(__file__), "..", "data", "plant_context")
    pc_files = sorted(f for f in os.listdir(pc_dir)
                      if f.endswith(".txt")) if os.path.isdir(pc_dir) else []
    pc_sel = st.multiselect("Описания схем/оборудования", pc_files,
                            default=pc_files[:1])
    pc_text = "\n\n".join(
        open(os.path.join(pc_dir, f), encoding="utf-8").read() for f in pc_sel)
    plant_context = st.text_area("Контекст (можно править)", pc_text, height=140)

# ----------------------------- основная область ----------------------------

st.header("1️⃣ Отчёт института по хвостам")
up = st.file_uploader("Загрузите .xlsx", type=["xlsx"])

if up:
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tf:
        tf.write(up.getvalue())
        xlsx_path = tf.name

    rep = parse_tailings_xlsx(xlsx_path)
    diag = diagnose(rep).to_dict()
    st.session_state["diag"] = diag
    st.session_state["source_name"] = up.name

    t = diag["totals"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Потери Ni, т", f"{t['total_losses_el28_t']:,.0f}".replace(",", " "))
    c2.metric("Извлекаемо Ni, т",
              f"{t['recoverable_el28_t']:,.0f}".replace(",", " "),
              f"{t['recoverable_share_el28_pct']}%")
    c3.metric("Потери Cu, т", f"{t['total_losses_el29_t']:,.0f}".replace(",", " "))
    c4.metric("Извлекаемо Cu, т",
              f"{t['recoverable_el29_t']:,.0f}".replace(",", " "),
              f"{t['recoverable_share_el29_pct']}%")

    ch_df = pd.DataFrame(diag["channels"])
    if not ch_df.empty:
        show = ch_df[["element_name", "stream", "size_class", "mineral",
                      "tons", "pct_of_recoverable"]].rename(columns={
            "element_name": "Элемент", "stream": "Поток",
            "size_class": "Класс, мкм", "mineral": "Форма",
            "tons": "Тонны", "pct_of_recoverable": "% потерь"})
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Каналы извлекаемых потерь")
            st.dataframe(show, use_container_width=True, hide_index=True)
        with right:
            st.subheader("Структура потерь")
            plot = ch_df.copy()
            plot["канал"] = (plot["stream"].str[:4] + " " + plot["size_class"]
                             + " " + plot["mineral"].str[:12])
            st.bar_chart(plot.set_index("канал")["tons"], horizontal=True)

    if diag.get("warnings"):
        with st.expander(f"⚠️ Предупреждения по данным ({len(diag['warnings'])})"):
            for w in diag["warnings"]:
                st.text("• " + w)

    st.header("2️⃣ Генерация гипотез")
    if st.button("🚀 Сгенерировать", type="primary"):
        retr = get_retriever(kb_path, use_dense)
        engine = HypothesisEngine(get_llm(backend, base_url, model, temp), retr)
        with st.spinner("Генерирую гипотезы…"):
            try:
                hyps = engine.generate(
                    diag, n=n_hyp, constraints=constraints or None,
                    plant_context=plant_context or None,
                    weights={"novelty": w_nov, "impact": w_imp,
                             "feasibility": w_fea, "risk": w_rsk},
                    with_roadmaps=n_road)
                st.session_state["result"] = {
                    "source": st.session_state["source_name"],
                    "diagnosis": diag,
                    "hypotheses": [h.to_dict() for h in hyps]}
            except Exception as e:
                st.error(f"Ошибка генерации: {e}")

# ----------------------------- результаты ----------------------------------

res = st.session_state.get("result")
if res:
    st.header("3️⃣ Ранжированные гипотезы")
    retr = get_retriever(kb_path, use_dense)
    engine = HypothesisEngine(get_llm(backend, base_url, model, temp), retr)

    for i, h in enumerate(res["hypotheses"], 1):
        eff = (f" · ~{h['expected_effect_t']:.0f} т/год"
               if h.get("expected_effect_t") else "")
        with st.expander(f"**{i}. {h['hypothesis']}**  ·  балл {h['score']:.2f}{eff}",
                         expanded=(i <= 3)):
            a, b, c, d = st.columns(4)
            a.metric("Новизна", f"{h['novelty']}/5")
            b.metric("Эффект", f"{h['impact']}/5")
            c.metric("Реализуемость", f"{h['feasibility']}/5")
            d.metric("Риск", f"{h['risk']}/5")

            st.markdown(f"**Канал потерь:** {h['target_channel']}")
            st.markdown(f"**Механизм:** {h['mechanism']}")
            st.markdown(f"**Обоснование:** {h['justification']}")
            if h.get("verification_plan"):
                st.markdown(f"**План проверки:** {h['verification_plan']}")
            if h.get("success_criteria"):
                st.markdown(f"**Критерий успеха:** {h['success_criteria']}")
            if h.get("novelty_note"):
                st.info("Новизна: " + h["novelty_note"])
            for ev in h.get("evidence_refs", []):
                st.caption(f"📖 {ev['title']}, {ev['pages']}: «{ev['text'][:250]}…»")
            if h.get("roadmap"):
                st.markdown("**Дорожная карта:**")
                st.table(pd.DataFrame(h["roadmap"]))

            f1, f2, _ = st.columns([1, 1, 4])
            if f1.button("👍 Принята", key=f"ok{i}"):
                engine.mark_feedback(h["hypothesis"], "подтверждена")
                st.toast("Учтено — попадёт в контекст следующих генераций")
            if f2.button("👎 Отклонена", key=f"no{i}"):
                engine.mark_feedback(h["hypothesis"], "отклонена экспертом")
                st.toast("Учтено")

    st.header("4️⃣ Экспорт")
    e1, e2, e3 = st.columns(3)
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tf:
        export_docx(res, tf.name)
        e1.download_button("📄 Отчёт DOCX", open(tf.name, "rb").read(),
                           "hypotheses_report.docx")
    e2.download_button("📊 Задачи CSV", export_csv(res).encode("utf-8-sig"),
                       "tasks.csv")
    e3.download_button("🔗 Задачи JSON (Jira/YouTrack)",
                       export_tasks_json(res).encode(), "tasks.json")
else:
    if not up:
        st.info("Загрузите отчёт по хвостам (например, «Хвосты ТОФ_2.xlsx» из "
                "материалов кейса), чтобы начать.")
