# -*- coding: utf-8 -*-
"""
OCR сканированных PDF (например, Лодейщиков, 455 стр.) -> чанки в общий JSONL.

Запуск на ВМ (T4 не нужна, хватает CPU; ~1-2 сек/стр на ядро):
    sudo apt-get install -y tesseract-ocr poppler-utils
    wget https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/rus.traineddata \
         -O /usr/share/tesseract-ocr/5/tessdata/rus.traineddata
    python3 ocr_scan.py ../books/geokniga_lodeyshchikov...pdf ../data/ocr_lod \
            --append ../data/kb_chunks.jsonl

Возобновляемость: страницы, для которых уже есть .txt в out_dir, пропускаются —
можно прерывать и перезапускать.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

import fitz

from ingest import Chunk, clean_page_text, split_sentences, BOOK_TITLES, \
    CHUNK_CHARS, OVERLAP_CHARS


def ocr_page(pdf_path: str, page_no: int, out_dir: str, dpi: int = 200) -> str:
    """Растеризация + tesseract одной страницы. Возвращает путь к .txt."""
    txt_path = os.path.join(out_dir, f"p{page_no:04d}.txt")
    if os.path.exists(txt_path) and os.path.getsize(txt_path) > 0:
        return txt_path  # уже сделано (resume)
    png_prefix = os.path.join(out_dir, f"p{page_no:04d}")
    subprocess.run(
        ["pdftoppm", "-f", str(page_no), "-l", str(page_no), "-r", str(dpi),
         "-gray", "-png", pdf_path, png_prefix],
        check=True, capture_output=True,
    )
    # pdftoppm добавляет суффикс номера страницы
    pngs = [p for p in os.listdir(out_dir)
            if p.startswith(f"p{page_no:04d}") and p.endswith(".png")]
    if not pngs:
        raise RuntimeError(f"нет растра для стр. {page_no}")
    png = os.path.join(out_dir, pngs[0])
    res = subprocess.run(
        ["tesseract", png, "stdout", "-l", "rus+eng", "--psm", "3"],
        check=True, capture_output=True, text=True,
    )
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(res.stdout)
    os.remove(png)
    return txt_path


def run(pdf_path: str, out_dir: str, append_jsonl: str | None,
        workers: int = 4, dpi: int = 200,
        first: int = 1, last: int | None = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    n = doc.page_count
    doc.close()
    last = min(last or n, n)
    pages = list(range(first, last + 1))
    print(f"[ocr] {os.path.basename(pdf_path)}: страницы {first}-{last}, "
          f"{workers} процессов")

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(ocr_page, pdf_path, p, out_dir, dpi): p for p in pages}
        for fut in as_completed(futs):
            p = futs[fut]
            try:
                fut.result()
            except Exception as e:
                print(f"[ocr] стр. {p}: ОШИБКА {e}", file=sys.stderr)
            done += 1
            if done % 25 == 0:
                print(f"[ocr] {done}/{len(pages)}")

    # сборка чанков (та же логика окна, что в ingest)
    fname = os.path.basename(pdf_path)
    title = BOOK_TITLES.get(fname, fname) + " (OCR)"
    stream: list[tuple[int, str]] = []
    for p in pages:
        txt_path = os.path.join(out_dir, f"p{p:04d}.txt")
        if not os.path.exists(txt_path):
            continue
        t = clean_page_text(open(txt_path, encoding="utf-8").read())
        if len(t) < 80:
            continue
        for s in split_sentences(t):
            stream.append((p, s))

    chunks: list[Chunk] = []
    buf: list[tuple[int, str]] = []
    blen, idx = 0, 0
    for pno, sent in stream:
        buf.append((pno, sent))
        blen += len(sent)
        if blen >= CHUNK_CHARS:
            lo, hi = buf[0][0], buf[-1][0]
            chunks.append(Chunk(f"{fname}#ocr{idx:05d}", fname, title,
                                f"стр. {lo}" if lo == hi else f"стр. {lo}-{hi}",
                                " ".join(s for _, s in buf)))
            idx += 1
            keep, klen = [], 0
            for item in reversed(buf):
                klen += len(item[1])
                keep.append(item)
                if klen >= OVERLAP_CHARS:
                    break
            buf = list(reversed(keep))
            blen = sum(len(s) for _, s in buf)
    if buf and blen > OVERLAP_CHARS:
        lo, hi = buf[0][0], buf[-1][0]
        chunks.append(Chunk(f"{fname}#ocr{idx:05d}", fname, title,
                            f"стр. {lo}" if lo == hi else f"стр. {lo}-{hi}",
                            " ".join(s for _, s in buf)))

    print(f"[ocr] собрано {len(chunks)} чанков")
    if append_jsonl:
        with open(append_jsonl, "a", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        print(f"[ocr] дописано в {append_jsonl}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("out_dir")
    ap.add_argument("--append", default=None, help="дописать чанки в JSONL")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=None)
    a = ap.parse_args()
    run(a.pdf, a.out_dir, a.append, a.workers, a.dpi, a.first, a.last)
