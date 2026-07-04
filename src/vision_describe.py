# -*- coding: utf-8 -*-
"""
Блок D: схемы флотации и регламенты (PNG) -> структурированные текстовые
описания для контекста генерации гипотез.

Однократный офлайн-проход vision-моделью; результаты кэшируются в
data/plant_context/*.txt и дальше используются без модели.

Варианты бэкенда:
  * vLLM + Qwen2-VL на ВМ (локально):
      vllm serve Qwen/Qwen2-VL-7B-Instruct --max-model-len 8192
      python3 vision_describe.py ../schemes --backend openai
  * Anthropic API:
      ANTHROPIC_API_KEY=... python3 vision_describe.py ../schemes --backend anthropic

Промпт заточен под обогащение: извлекаем стадии, аппараты, точки выхода
хвостов — то, к чему привязываются гипотезы.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.request

VISION_PROMPT = """Это технологическая схема обогатительной фабрики (или список \
оборудования / фрагмент регламента) из области флотационного обогащения \
медно-никелевых руд. Составь структурированное текстовое описание для \
инженера-технолога:

1. СТАДИИ: перечисли по порядку стадии процесса (дробление, измельчение с числом \
стадий, классификация, виды флотации: основная/контрольная/перечистная/пирротиновая, \
магнитная сепарация, сгущение и т.д.), с указанием связей (что куда возвращается, \
циркулирующие нагрузки).
2. ОБОРУДОВАНИЕ: аппараты с типами и размерами, если указаны (мельницы МШЦ/ММС, \
гидроциклоны и их диаметры, классификаторы, флотомашины, грохоты, насосы).
3. ТОЧКИ ОБРАЗОВАНИЯ ХВОСТОВ: из каких операций уходят отвальные хвосты \
(породные, пирротиновые), что перед ними по потоку.
4. ПАРАМЕТРЫ: числовые режимы, если читаются (плотность, крупность, проценты).

Пиши только то, что видно на изображении; неразборчивое помечай [неразборчиво]. \
Без вступлений и выводов — только структурированное описание."""


def _b64(path: str) -> str:
    return base64.b64encode(open(path, "rb").read()).decode()


def describe_openai(img_path: str, base_url: str, model: str) -> str:
    body = json.dumps({
        "model": model, "max_tokens": 1500, "temperature": 0.1,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{_b64(img_path)}"}},
            {"type": "text", "text": VISION_PROMPT},
        ]}],
    }).encode()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer EMPTY"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def describe_anthropic(img_path: str, model: str = "claude-sonnet-4-6") -> str:
    body = json.dumps({
        "model": model, "max_tokens": 1500,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64",
                                         "media_type": "image/png",
                                         "data": _b64(img_path)}},
            {"type": "text", "text": VISION_PROMPT},
        ]}],
    }).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=body,
        headers={"Content-Type": "application/json",
                 "x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""),
                 "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())
    return "".join(b.get("text", "") for b in data.get("content", []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images_dir")
    ap.add_argument("--out", default="../data/plant_context")
    ap.add_argument("--backend", choices=["openai", "anthropic"], default="openai")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    ap.add_argument("--force", action="store_true", help="перегенерить кэш")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    imgs = sorted(f for f in os.listdir(a.images_dir)
                  if f.lower().endswith((".png", ".jpg", ".jpeg")))
    for f in imgs:
        out_path = os.path.join(a.out, os.path.splitext(f)[0] + ".txt")
        if os.path.exists(out_path) and not a.force:
            print(f"[skip] {f} (кэш)")
            continue
        src = os.path.join(a.images_dir, f)
        print(f"[vision] {f} …")
        try:
            text = (describe_openai(src, a.base_url, a.model)
                    if a.backend == "openai" else
                    describe_anthropic(src, a.model))
        except Exception as e:
            print(f"  ОШИБКА: {e}")
            continue
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(f"[Источник: {f}, авто-описание vision-моделью]\n\n{text}\n")
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
