# -*- coding: utf-8 -*-
"""
Экспорт результатов «Фабрики гипотез»:
  * export_docx()  — бизнес-отчёт .docx: сводка потерь, каналы, ранжированные
                     гипотезы с обоснованиями, цитатами и дорожными картами;
  * export_csv()   — плоская таблица гипотез (импорт в Jira/YouTrack/Excel);
  * export_tasks_json() — задачи в JSON (мост к API трекеров).

Вход — dict формата generate.py: {"source", "diagnosis", "hypotheses"}.
"""
from __future__ import annotations

import csv
import io
import json
from datetime import date

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor, Cm

ACCENT = RGBColor(0x1F, 0x4E, 0x79)
GRAY = RGBColor(0x66, 0x66, 0x66)


def _fmt_t(x) -> str:
    return f"{x:,.0f}".replace(",", " ") if isinstance(x, (int, float)) else "н/д"


def export_docx(result: dict, out_path: str) -> str:
    diag = result.get("diagnosis", {})
    hyps = result.get("hypotheses", [])
    doc = Document()

    # базовый стиль
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)

    # титул
    h = doc.add_heading("Фабрика гипотез — отчёт по снижению потерь", level=0)
    for r in h.runs:
        r.font.color.rgb = ACCENT
    p = doc.add_paragraph(
        f"Источник данных: {result.get('source', 'н/д')}   •   "
        f"Дата: {date.today().isoformat()}   •   "
        f"Гипотез: {len(hyps)}")
    p.runs[0].font.color.rgb = GRAY
    p.runs[0].font.size = Pt(9)

    # 1. сводка
    doc.add_heading("1. Диагностика потерь", level=1)
    doc.add_paragraph(diag.get("summary_ru", "—"))

    # таблица каналов
    channels = diag.get("channels", [])[:10]
    if channels:
        t = doc.add_table(rows=1, cols=6)
        t.style = "Light Grid Accent 1"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr = ["Элемент", "Поток", "Класс, мкм", "Форма", "Тонны", "% потерь"]
        for c, txt in zip(t.rows[0].cells, hdr):
            c.paragraphs[0].add_run(txt).bold = True
        for ch in channels:
            row = t.add_row().cells
            vals = [ch["element_name"].split(" (")[-1].rstrip(")"),
                    ch["stream"], ch["size_class"], ch["mineral"],
                    _fmt_t(ch["tons"]), f"{ch['pct_of_recoverable']}%"]
            for c, v in zip(row, vals):
                c.text = str(v)

    # 2. гипотезы
    doc.add_heading("2. Ранжированные гипотезы", level=1)
    for i, hyp in enumerate(hyps, 1):
        eff = (f" • ~{_fmt_t(hyp.get('expected_effect_t'))} т/год"
               if hyp.get("expected_effect_t") else "")
        hh = doc.add_heading(f"Гипотеза {i}. {hyp['hypothesis']}", level=2)
        for r in hh.runs:
            r.font.size = Pt(12)
        meta = doc.add_paragraph(
            f"Балл: {hyp.get('score', 0):.2f}{eff} • "
            f"новизна {hyp.get('novelty')}/5, эффект {hyp.get('impact')}/5, "
            f"реализуемость {hyp.get('feasibility')}/5, риск {hyp.get('risk')}/5")
        meta.runs[0].font.color.rgb = GRAY
        meta.runs[0].font.size = Pt(9)

        def _field(label, key):
            if hyp.get(key):
                p = doc.add_paragraph()
                p.add_run(label + ": ").bold = True
                p.add_run(str(hyp[key]))

        _field("Целевой канал потерь", "target_channel")
        _field("Механизм", "mechanism")
        _field("Обоснование", "justification")
        _field("План проверки", "verification_plan")
        _field("Критерий успеха", "success_criteria")
        if hyp.get("novelty_note"):
            p = doc.add_paragraph()
            p.add_run("Примечание по новизне: ").bold = True
            r = p.add_run(hyp["novelty_note"])
            r.font.color.rgb = GRAY

        refs = hyp.get("evidence_refs", [])
        if refs:
            p = doc.add_paragraph()
            p.add_run("Источники: ").bold = True
            for j, ev in enumerate(refs, 1):
                doc.add_paragraph(
                    f"[{j}] {ev['title']}, {ev['pages']}: «{ev['text'][:220]}…»",
                    style="List Bullet")

        rm = hyp.get("roadmap") or []
        if rm:
            p = doc.add_paragraph()
            p.add_run("Дорожная карта проверки:").bold = True
            t = doc.add_table(rows=1, cols=5)
            t.style = "Light List Accent 1"
            for c, txt in zip(t.rows[0].cells,
                              ["Этап", "Описание", "Ресурсы", "Нед.", "Критерий"]):
                c.paragraphs[0].add_run(txt).bold = True
            for stg in rm:
                row = t.add_row().cells
                for c, v in zip(row, [stg.get("stage", ""),
                                      stg.get("description", ""),
                                      stg.get("resources", ""),
                                      stg.get("duration_weeks", ""),
                                      stg.get("success_criterion", "")]):
                    c.text = str(v)

    # 3. методика
    doc.add_heading("3. Методика", level=1)
    doc.add_paragraph(
        "Каналы потерь рассчитаны детерминированно из отчёта института "
        "(извлекаемые формы: раскрытый/закрытый Pnt/Cp и миллерит для Ni, "
        "раскрытый/закрытый Pnt/Cp для Cu). Гипотезы сгенерированы LLM на "
        "факт-базе диагностики с обязательной привязкой к источникам; новизна "
        "проверена поиском дублей по базе знаний; ранжирование — взвешенная "
        "сумма критериев с настраиваемыми весами.")

    doc.save(out_path)
    return out_path


def export_csv(result: dict, out_path: str | None = None) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    w.writerow(["rank", "score", "hypothesis", "target_channel",
                "expected_effect_t", "novelty", "impact", "feasibility",
                "risk", "verification_plan", "success_criteria", "sources"])
    for i, h in enumerate(result.get("hypotheses", []), 1):
        srcs = " | ".join(f"{e['title']}, {e['pages']}"
                          for e in h.get("evidence_refs", []))
        w.writerow([i, h.get("score"), h.get("hypothesis"),
                    h.get("target_channel"), h.get("expected_effect_t"),
                    h.get("novelty"), h.get("impact"), h.get("feasibility"),
                    h.get("risk"), h.get("verification_plan"),
                    h.get("success_criteria"), srcs])
    data = buf.getvalue()
    if out_path:
        open(out_path, "w", encoding="utf-8-sig").write(data)
        return out_path
    return data


def export_tasks_json(result: dict, out_path: str | None = None) -> str:
    """Задачи в формате, готовом к POST в Jira/YouTrack API."""
    tasks = []
    for i, h in enumerate(result.get("hypotheses", []), 1):
        tasks.append({
            "summary": f"[Гипотеза {i}] {h['hypothesis'][:120]}",
            "description": (
                f"Канал потерь: {h.get('target_channel', '')}\n"
                f"Механизм: {h.get('mechanism', '')}\n"
                f"Обоснование: {h.get('justification', '')}\n"
                f"План проверки: {h.get('verification_plan', '')}\n"
                f"Критерий успеха: {h.get('success_criteria', '')}"),
            "labels": ["hypothesis-factory"],
            "priority": "High" if i <= 3 else "Medium",
            "customFields": {"score": h.get("score"),
                             "expected_effect_t": h.get("expected_effect_t")},
        })
    data = json.dumps({"tasks": tasks}, ensure_ascii=False, indent=2)
    if out_path:
        open(out_path, "w", encoding="utf-8").write(data)
        return out_path
    return data


if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hyps_mock.json"
    res = json.load(open(src, encoding="utf-8"))
    print(export_docx(res, "/tmp/report.docx"))
    print(export_csv(res, "/tmp/tasks.csv"))
    print(export_tasks_json(res, "/tmp/tasks.json"))
