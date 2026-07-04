# -*- coding: utf-8 -*-
"""
Ядро «Фабрики гипотез»: диагностика + RAG + LLM -> ранжированные гипотезы.

Пайплайн generate():
  1. evidence: для каждого канала потерь — retrieval цитат из базы знаний
     (запрос строится из причины и направлений канала);
  2. промпт: факт-база (числа из блока A, цитаты, few-shot экспертов) -> LLM;
  3. парс строгого JSON, валидация полей;
  4. новизна: повторный retrieval по тексту гипотезы; близкий дубль в базе
     знаний или в истории фидбэка -> новизна вниз / пометка;
  5. ранжирование: score = w_n*novelty + w_i*impact + w_f*feasibility - w_r*risk
     (веса настраиваются экспертом);
  6. опционально: дорожная карта проверки для топ-гипотез.

Фидбэк: mark_feedback() пишет вердикты экспертов в JSONL; при следующей
генерации подтверждённые/опровергнутые гипотезы попадают в промпт
(обучение в контексте) и в проверку дублей.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

from retriever import HybridRetriever, tokenize
from prompts import (SYSTEM_PROMPT, ROADMAP_SYSTEM, build_fact_base,
                     build_user_prompt, build_roadmap_prompt, extract_json)

DEFAULT_WEIGHTS = {"novelty": 0.2, "impact": 0.35, "feasibility": 0.3, "risk": 0.15}

REQUIRED_FIELDS = ("hypothesis", "target_channel", "mechanism", "justification",
                   "novelty", "feasibility", "impact", "risk")


@dataclass
class Hypothesis:
    hypothesis: str
    target_channel: str
    mechanism: str
    justification: str
    evidence_ids: list[str] = field(default_factory=list)
    evidence_refs: list[dict] = field(default_factory=list)  # развёрнутые ссылки
    novelty: int = 3
    feasibility: int = 3
    impact: int = 3
    risk: int = 3
    expected_effect_t: float | None = None
    verification_plan: str = ""
    success_criteria: str = ""
    score: float = 0.0
    novelty_note: str = ""
    roadmap: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class HypothesisEngine:
    def __init__(self, llm, retriever: HybridRetriever,
                 feedback_path: str = "../data/feedback.jsonl"):
        self.llm = llm
        self.retriever = retriever
        self.feedback_path = feedback_path

    # ------------------------ evidence ------------------------------------

    def _channel_query(self, ch: dict) -> str:
        base = {"Раскрытый Pnt/Cp": "флотация раскрытых зерен",
                "Закрытый Pnt/Cp": "сростки раскрытие измельчение",
                "Миллерит": "миллерит флотация никель"}.get(ch["mineral"], "")
        size = {"coarse": "крупные частицы", "middle": "",
                "fine": "тонкие шламы"}.get(ch.get("coarseness", ""), "")
        dirs = " ".join(ch.get("directions", [])[:2])
        return f"{base} {size} потери {dirs}"[:200]

    def gather_evidence(self, diag: dict, per_channel: int = 2) -> dict[int, list[dict]]:
        ev: dict[int, list[dict]] = {}
        for i, ch in enumerate(diag.get("channels", [])):
            hits = self.retriever.search(self._channel_query(ch), per_channel)
            ev[i] = [dict(id=h.chunk_id, title=h.title, pages=h.pages,
                          text=h.text) for h in hits]
        return ev

    # ------------------------ новизна -------------------------------------

    def _novelty_check(self, hyp: Hypothesis) -> None:
        """Дубли против базы знаний и против истории фидбэка."""
        q = hyp.hypothesis + " " + hyp.mechanism
        hits = self.retriever.search(q, 1)
        if hits:
            overlap = _jaccard(tokenize(q), tokenize(hits[0].text))
            if overlap > 0.45:
                hyp.novelty = min(hyp.novelty, 2)
                hyp.novelty_note = (f"близко к известному решению: "
                                    f"{hits[0].title}, {hits[0].pages}")
        for fb in self._load_feedback():
            overlap = _jaccard(tokenize(hyp.hypothesis),
                               tokenize(fb.get("hypothesis", "")))
            if overlap > 0.6:
                verdict = fb.get("verdict", "")
                hyp.novelty_note = (hyp.novelty_note + "; " if hyp.novelty_note
                                    else "") + f"похожая гипотеза уже {verdict}"
                if verdict == "опровергнута":
                    hyp.risk = max(hyp.risk, 4)

    # ------------------------ фидбэк --------------------------------------

    def _load_feedback(self) -> list[dict]:
        if not os.path.exists(self.feedback_path):
            return []
        with open(self.feedback_path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def mark_feedback(self, hypothesis_text: str, verdict: str,
                      comment: str = "") -> None:
        """verdict: 'подтверждена' | 'опровергнута' | 'отклонена экспертом'."""
        os.makedirs(os.path.dirname(self.feedback_path) or ".", exist_ok=True)
        with open(self.feedback_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(hypothesis=hypothesis_text, verdict=verdict,
                                    comment=comment), ensure_ascii=False) + "\n")

    def _feedback_notes(self) -> str | None:
        fb = self._load_feedback()
        if not fb:
            return None
        return "\n".join(f"- «{x['hypothesis'][:120]}» — {x['verdict']}"
                         + (f" ({x['comment']})" if x.get("comment") else "")
                         for x in fb[-15:])

    # ------------------------ генерация -----------------------------------

    def generate(self, diag: dict, n: int = 10,
                 plant_context: str | None = None,
                 constraints: str | None = None,
                 weights: dict | None = None,
                 with_roadmaps: int = 0) -> list[Hypothesis]:
        weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        evidence = self.gather_evidence(diag)
        fact_base = build_fact_base(diag, evidence, plant_context, constraints,
                                    self._feedback_notes())
        raw = self.llm.complete(SYSTEM_PROMPT, build_user_prompt(fact_base, n))
        data = extract_json(raw)

        ev_index = {e["id"]: e for lst in evidence.values() for e in lst}
        hyps: list[Hypothesis] = []
        for h in data.get("hypotheses", []):
            if not all(k in h for k in REQUIRED_FIELDS):
                continue
            hyp = Hypothesis(
                hypothesis=str(h["hypothesis"]),
                target_channel=str(h["target_channel"]),
                mechanism=str(h["mechanism"]),
                justification=str(h["justification"]),
                evidence_ids=[str(x) for x in h.get("evidence_ids", [])],
                novelty=_clamp(h["novelty"]), feasibility=_clamp(h["feasibility"]),
                impact=_clamp(h["impact"]), risk=_clamp(h["risk"]),
                expected_effect_t=_flt(h.get("expected_effect_t")),
                verification_plan=str(h.get("verification_plan", "")),
                success_criteria=str(h.get("success_criteria", "")),
            )
            hyp.evidence_refs = [ev_index[i] for i in hyp.evidence_ids
                                 if i in ev_index]
            self._novelty_check(hyp)
            hyp.score = round(
                weights["novelty"] * hyp.novelty + weights["impact"] * hyp.impact
                + weights["feasibility"] * hyp.feasibility
                - weights["risk"] * hyp.risk, 3)
            hyps.append(hyp)

        hyps.sort(key=lambda x: x.score, reverse=True)

        for hyp in hyps[:with_roadmaps]:
            try:
                rm = extract_json(self.llm.complete(
                    ROADMAP_SYSTEM, build_roadmap_prompt(hyp.to_dict())))
                hyp.roadmap = rm.get("roadmap", [])
            except Exception as e:
                hyp.roadmap = [{"stage": "ошибка генерации", "description": str(e)}]
        return hyps


# ------------------------------ утилиты ------------------------------------

def _clamp(v, lo=1, hi=5) -> int:
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return 3


def _flt(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa or sb else 0.0


if __name__ == "__main__":
    import sys
    from retriever import load_chunks
    from llm_client import MockLLM

    diag_path = sys.argv[1] if len(sys.argv) > 1 else \
        "../data/khvosty_tof_2_diagnosis.json"
    diag = json.load(open(diag_path, encoding="utf-8"))
    engine = HypothesisEngine(
        MockLLM(), HybridRetriever(load_chunks("../data/kb_chunks.jsonl")))
    for h in engine.generate(diag, n=6):
        print(f"[{h.score:5.2f}] {h.hypothesis} -> {h.target_channel[:60]}")
