# -*- coding: utf-8 -*-
"""
Ингест базы знаний: PDF (учебники, статьи, отчёты) -> чанки с метаданными.

Пайплайн:
  1. PyMuPDF: постраничное извлечение текста (текстовый слой).
     Страницы без слоя помечаются -> кандидаты на OCR (см. ocr_scan.py).
  2. Очистка: склейка переносов слов, схлопывание пробелов, отбрасывание
     колонтитулов-номеров страниц, страниц-огрызков.
  3. Чанкинг: скользящее окно по предложениям, ~CHUNK_CHARS символов
     с перекрытием OVERLAP_CHARS. Метаданные: книга, страницы, chunk_id.

Выход: JSONL (один чанк = одна строка) — формат-мост к любому индексу
(BM25 здесь же, dense-эмбеддинги на ВМ).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict

import fitz  # PyMuPDF

CHUNK_CHARS = 1400      # ~350-450 токенов для русского
OVERLAP_CHARS = 250
MIN_PAGE_CHARS = 80     # короче — считаем страницу пустой/сканом


# ------------------------------ очистка ------------------------------------

_SOFT_HYPHEN = "\u00ad"


def clean_page_text(t: str) -> str:
    t = t.replace(_SOFT_HYPHEN, "")
    # склейка переносов: "решет-\nкой" / "решет­\nкой" -> "решеткой"
    t = re.sub(r"(\w)[-–]\s*\n\s*(\w)", r"\1\2", t)
    # перенос строки внутри абзаца -> пробел (пустые строки сохраняем)
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    # выкинуть одинокие номера страниц
    t = re.sub(r"^\s*\d{1,4}\s*$", "", t, flags=re.M)
    return t.strip()


_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯA-ZЁ«\d])")


def split_sentences(t: str) -> list[str]:
    parts = []
    for para in t.split("\n\n"):
        para = para.strip()
        if para:
            parts.extend(s.strip() for s in _SENT_SPLIT.split(para) if s.strip())
    return parts


# ------------------------------ модель -------------------------------------

@dataclass
class Chunk:
    chunk_id: str
    source: str          # имя файла книги
    title: str           # человекочитаемое название
    pages: str           # "стр. 50-51"
    text: str


BOOK_TITLES = {
    "geokniga-flotacionnye-metody-obogashcheniya_0.pdf":
        "Флотационные методы обогащения",
    "geokniga-metallurgiya-blagorodnyh-metallov_0.pdf":
        "Металлургия благородных металлов",
    "geokniga-tehnologiyaobogashcheniyapoleznyhiskopaemyh.pdf":
        "Технология обогащения полезных ископаемых",
    "tehnologiya_izvlecheniya_zolota_i_serebra_iz_upornogo_zolotosoderzhaschego.pdf":
        "Извлечение Au/Ag из упорного золотосодержащего сырья (статья)",
    "geokniga_lodeyshchikovvvtehnologiyaizvlecheniyazolotaiserebraizupornyh1.pdf":
        "Лодейщиков. Технология извлечения золота и серебра из упорных руд",
}


# ------------------------------ ингест -------------------------------------

def extract_pages(pdf_path: str) -> tuple[list[tuple[int, str]], list[int]]:
    """-> ([(page_no, text)], [страницы без текстового слоя])."""
    doc = fitz.open(pdf_path)
    pages, empty = [], []
    for i, page in enumerate(doc, 1):
        t = clean_page_text(page.get_text("text"))
        if len(t) < MIN_PAGE_CHARS:
            empty.append(i)
        else:
            pages.append((i, t))
    doc.close()
    return pages, empty


def chunk_book(pdf_path: str) -> tuple[list[Chunk], dict]:
    fname = os.path.basename(pdf_path)
    title = BOOK_TITLES.get(fname, fname)
    pages, empty = extract_pages(pdf_path)

    # поток предложений с номерами страниц
    stream: list[tuple[int, str]] = []
    for pno, text in pages:
        for s in split_sentences(text):
            stream.append((pno, s))

    chunks: list[Chunk] = []
    buf: list[tuple[int, str]] = []
    buf_len = 0
    idx = 0

    def flush():
        nonlocal buf, buf_len, idx
        if not buf:
            return
        p_lo, p_hi = buf[0][0], buf[-1][0]
        pages_str = f"стр. {p_lo}" if p_lo == p_hi else f"стр. {p_lo}-{p_hi}"
        chunks.append(Chunk(
            chunk_id=f"{fname}#{idx:05d}",
            source=fname, title=title, pages=pages_str,
            text=" ".join(s for _, s in buf),
        ))
        idx += 1
        # перекрытие: оставить хвост ~OVERLAP_CHARS
        keep, klen = [], 0
        for item in reversed(buf):
            klen += len(item[1])
            keep.append(item)
            if klen >= OVERLAP_CHARS:
                break
        buf = list(reversed(keep))
        buf_len = sum(len(s) for _, s in buf)

    for pno, sent in stream:
        buf.append((pno, sent))
        buf_len += len(sent)
        if buf_len >= CHUNK_CHARS:
            flush()
    # финальный неполный чанк (без самоперекрытия)
    if buf and buf_len > OVERLAP_CHARS:
        p_lo, p_hi = buf[0][0], buf[-1][0]
        chunks.append(Chunk(
            chunk_id=f"{fname}#{idx:05d}", source=fname, title=title,
            pages=f"стр. {p_lo}" if p_lo == p_hi else f"стр. {p_lo}-{p_hi}",
            text=" ".join(s for _, s in buf),
        ))

    stats = dict(file=fname, title=title, pages_with_text=len(pages),
                 pages_empty=len(empty), chunks=len(chunks))
    return chunks, stats


def ingest_dir(books_dir: str, out_jsonl: str) -> list[dict]:
    all_stats = []
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for fname in sorted(os.listdir(books_dir)):
            if not fname.lower().endswith(".pdf"):
                continue
            chunks, stats = chunk_book(os.path.join(books_dir, fname))
            for c in chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
            all_stats.append(stats)
            print(f"[ingest] {stats['title']}: {stats['pages_with_text']} стр. "
                  f"с текстом, {stats['pages_empty']} пустых/скан, "
                  f"{stats['chunks']} чанков")
    return all_stats


if __name__ == "__main__":
    import sys
    books = sys.argv[1] if len(sys.argv) > 1 else "../books"
    out = sys.argv[2] if len(sys.argv) > 2 else "../data/kb_chunks.jsonl"
    ingest_dir(books, out)
    print(f"-> {out}")
