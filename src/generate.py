# -*- coding: utf-8 -*-
"""
CLI «Фабрики гипотез»: xlsx отчёта института -> ранжированные гипотезы (JSON).

Примеры:
  # смоук без модели (механика пайплайна):
  python3 generate.py ../data/khvosty_tof_2.xlsx --llm mock

  # локальная модель на ВМ (vLLM, OpenAI-совместимый эндпоинт):
  python3 generate.py ../data/khvosty_tof_2.xlsx --llm openai \
      --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-14B-Instruct-AWQ \
      --n 12 --roadmaps 3 --out hypotheses_tof.json

  # облако (если разрешено): ANTHROPIC_API_KEY=... python3 generate.py ... --llm anthropic
"""
from __future__ import annotations

import argparse
import json
import sys

from tailings_parser import parse_tailings_xlsx
from diagnostics import diagnose, render_report
from retriever import load_chunks, HybridRetriever
from hypothesis_engine import HypothesisEngine
from llm_client import MockLLM, OpenAICompatClient, AnthropicClient


def make_llm(a):
    if a.llm == "mock":
        return MockLLM()
    if a.llm == "openai":
        return OpenAICompatClient(base_url=a.base_url, model=a.model,
                                  temperature=a.temperature)
    if a.llm == "anthropic":
        return AnthropicClient(model=a.model or "claude-sonnet-4-6")
    raise ValueError(a.llm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", help="отчёт института по хвостам (.xlsx)")
    ap.add_argument("--kb", default="../data/kb_chunks.jsonl")
    ap.add_argument("--llm", choices=["mock", "openai", "anthropic"], default="mock")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--roadmaps", type=int, default=0,
                    help="дорожные карты для топ-N гипотез")
    ap.add_argument("--dense", action="store_true",
                    help="dense-эмбеддинги (нужен GPU/кэш)")
    ap.add_argument("--constraints", default=None)
    ap.add_argument("--plant-context", default=None,
                    help="путь к txt с описанием схемы/оборудования")
    ap.add_argument("--w-novelty", type=float, default=0.2)
    ap.add_argument("--w-impact", type=float, default=0.35)
    ap.add_argument("--w-feasibility", type=float, default=0.3)
    ap.add_argument("--w-risk", type=float, default=0.15)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    print("[1/4] Парсинг и диагностика…", file=sys.stderr)
    diag = diagnose(parse_tailings_xlsx(a.xlsx)).to_dict()
    print(render_report_head(diag), file=sys.stderr)

    print("[2/4] Индекс базы знаний…", file=sys.stderr)
    retr = HybridRetriever(load_chunks(a.kb), use_dense=a.dense)

    print("[3/4] Генерация гипотез…", file=sys.stderr)
    plant = open(a.plant_context, encoding="utf-8").read() if a.plant_context else None
    engine = HypothesisEngine(make_llm(a), retr)
    hyps = engine.generate(
        diag, n=a.n, plant_context=plant, constraints=a.constraints,
        weights={"novelty": a.w_novelty, "impact": a.w_impact,
                 "feasibility": a.w_feasibility, "risk": a.w_risk},
        with_roadmaps=a.roadmaps)

    print("[4/4] Результат:", file=sys.stderr)
    out = {"source": a.xlsx, "diagnosis": diag,
           "hypotheses": [h.to_dict() for h in hyps]}
    if a.out:
        json.dump(out, open(a.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print(f"-> {a.out}", file=sys.stderr)
    for i, h in enumerate(hyps, 1):
        eff = f", ~{h.expected_effect_t:.0f} т/год" if h.expected_effect_t else ""
        print(f"{i:2d}. [{h.score:.2f}{eff}] {h.hypothesis}")
        print(f"      канал: {h.target_channel}")
        if h.novelty_note:
            print(f"      новизна: {h.novelty_note}")


def render_report_head(diag: dict) -> str:
    return diag.get("summary_ru", "").split("Главные каналы")[0].strip()


if __name__ == "__main__":
    main()
