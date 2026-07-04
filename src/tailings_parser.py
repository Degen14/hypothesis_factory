# -*- coding: utf-8 -*-
"""
Парсер отчётов института по хвостам обогатительных фабрик (Норникель).

Структура файла (лист "Итог"):
  1) Баланс: поступило в переработку (шихта руд, материал пруда), отвальные хвосты
  2) Один или два потока хвостов: породные и (опционально) пирротиновые.
     Для каждого потока:
       - строка "Хвосты <тип>": СМТ, содержание/тонны Элемента 28 (Ni) и 29 (Cu)
       - таблица классов крупности (+125 ... -10 мкм)
       - для каждого класса: минералогический блок
         (Раскрытый Pnt/Cp, Закрытый Pnt/Cp, Примесь в пирротине,
          Силикатная форма/Валлериит, Пирит..., Миллерит)
         + строки "Извлекаемый металл" / "Не извлекаемый металл"

Устойчивость: битые формулы (#REF!, #DIV/0!...), пропуски, вариативные
пробелы в метках классов ("-71 + 45" vs " -71 +45"), вариативные имена
минералов ("Пирит" vs "Пирит/Другие Элемент 29 сульфиды").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Optional

from openpyxl import load_workbook

# ----------------------------- утилиты -----------------------------------

_ERR_STRINGS = {"#REF!", "#DIV/0!", "#N/A", "#VALUE!", "#NAME?", "#NULL!", "#NUM!"}


def _num(v) -> Optional[float]:
    """Безопасное приведение к float: ошибки формул и мусор -> None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s or s in _ERR_STRINGS:
        return None
    s = s.replace(",", ".").replace("\u00a0", "").replace(" ", "")
    try:
        return float(s)
    except ValueError:
        return None


def _norm(s) -> str:
    """Нормализация текстовой метки: схлопнуть пробелы, нижний регистр."""
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s)).strip().lower()


_CLASS_RE = re.compile(r"^([+\-]\s*\d+)(\s*[+\-]\s*\d+)?(\s*мкм)?$")


def _norm_class(s) -> Optional[str]:
    """'-125 +71', ' -71 + 45 мкм' -> канонич. '-125+71'. None если не класс."""
    t = _norm(s).replace("мкм", "").strip()
    t = re.sub(r"\s+", "", t)
    if re.fullmatch(r"[+\-]\d+([+\-]\d+)?", t):
        return t
    return None


MINERAL_CANON = {
    "раскрытый": "Раскрытый Pnt/Cp",
    "закрытый": "Закрытый Pnt/Cp",
    "примесь в пирротине": "Примесь в пирротине",
    "силикатная": "Силикатная форма/Валлериит",
    "пирит": "Пирит/Другие сульфиды",
    "миллерит": "Миллерит",
}

# извлекаемые формы по методичке "Как читать отчет института по хвостам"
RECOVERABLE_MINERALS = {
    "el28": {"Раскрытый Pnt/Cp", "Закрытый Pnt/Cp", "Миллерит"},  # Ni
    "el29": {"Раскрытый Pnt/Cp", "Закрытый Pnt/Cp"},              # Cu
}

ELEMENT_NAMES = {"el28": "Элемент 28 (Ni)", "el29": "Элемент 29 (Cu)"}


def _canon_mineral(label: str) -> Optional[str]:
    n = _norm(label)
    for key, canon in MINERAL_CANON.items():
        if n.startswith(key):
            return canon
    return None


# ----------------------------- модель данных ------------------------------

@dataclass
class MineralLoss:
    mineral: str
    el28_share_pct: Optional[float] = None
    el28_t: Optional[float] = None
    el29_share_pct: Optional[float] = None
    el29_t: Optional[float] = None


@dataclass
class SizeClassBlock:
    label: str                      # канонич.: '+125', '-125+71', ... '-10'
    share_pct: Optional[float] = None
    el28_share_pct: Optional[float] = None
    el28_t: Optional[float] = None
    el29_share_pct: Optional[float] = None
    el29_t: Optional[float] = None
    minerals: dict[str, MineralLoss] = field(default_factory=dict)
    # строки "Извлекаемый металл" из файла (если не биты)
    recoverable_el28_t_file: Optional[float] = None
    recoverable_el29_t_file: Optional[float] = None

    def recoverable_t(self, el: str) -> Optional[float]:
        """Извлекаемые тонны: из файла, иначе пересчёт по минералогии."""
        v = self.recoverable_el28_t_file if el == "el28" else self.recoverable_el29_t_file
        if v is not None:
            return v
        vals = [
            getattr(m, f"{el}_t")
            for name, m in self.minerals.items()
            if name in RECOVERABLE_MINERALS[el] and getattr(m, f"{el}_t") is not None
        ]
        return sum(vals) if vals else None


@dataclass
class TailingsStream:
    name: str                       # 'породные' | 'пирротиновые' | 'отвальные'
    smt: Optional[float] = None
    el28_pct: Optional[float] = None
    el28_t: Optional[float] = None
    el29_pct: Optional[float] = None
    el29_t: Optional[float] = None
    size_classes: list[SizeClassBlock] = field(default_factory=list)
    # контрольные строки "Итого извлекаемый металл" из файла
    total_recoverable_el28_t_file: Optional[float] = None
    total_recoverable_el29_t_file: Optional[float] = None

    @property
    def is_combined(self) -> bool:
        """Сводный блок 'отвальные' = породные + пирротиновые (не суммировать!)."""
        return self.name == "отвальные"


@dataclass
class TailingsReport:
    source_file: str
    feed_smt: Optional[float] = None
    feed_el28_t: Optional[float] = None
    feed_el29_t: Optional[float] = None
    dump_tailings_smt: Optional[float] = None
    dump_tailings_el28_t: Optional[float] = None
    dump_tailings_el29_t: Optional[float] = None
    streams: list[TailingsStream] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------- парсер -----------------------------------

def parse_tailings_xlsx(path: str, sheet: Optional[str] = None) -> TailingsReport:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet] if sheet else wb[wb.sheetnames[0]]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]

    rep = TailingsReport(source_file=path)

    def cell(r: list, i: int):
        return r[i] if i < len(r) else None

    stream: Optional[TailingsStream] = None
    cur_class: Optional[SizeClassBlock] = None
    mode = None  # None | 'size_table' | 'minerals'

    for ridx, row in enumerate(rows):
        label = cell(row, 1)
        nlabel = _norm(label)
        if not nlabel:
            continue
        c2, c3, c4, c5, c6 = (cell(row, i) for i in range(2, 7))

        # --- баланс в шапке ---
        if nlabel == "итого" and mode is None and stream is None:
            rep.feed_smt = _num(c2) or rep.feed_smt
            rep.feed_el28_t = _num(c4) or rep.feed_el28_t
            rep.feed_el29_t = _num(c6) or rep.feed_el29_t
            continue
        if nlabel.startswith("отвальные хвосты"):
            # берём первую встреченную (Факт), не перезаписываем Расчётом
            if rep.dump_tailings_smt is None:
                rep.dump_tailings_smt = _num(c2)
                rep.dump_tailings_el28_t = _num(c4)
                rep.dump_tailings_el29_t = _num(c6)
            continue

        # --- начало потока хвостов ---
        m = re.match(r"^хвосты\s+(породные|пирротиновые|отвальные)", nlabel)
        if m:
            # строка потока с содержанием (а не просто упоминание тоннажа)
            if _num(c3) is not None or _num(c4) is not None or stream is None:
                # если поток с таким именем уже есть — обновляем, не дублируем
                existing = next((s for s in rep.streams if s.name == m.group(1)), None)
                stream = existing or TailingsStream(name=m.group(1))
                if existing is None:
                    rep.streams.append(stream)
                stream.smt = _num(c2) or stream.smt
                stream.el28_pct = _num(c3) or stream.el28_pct
                stream.el28_t = _num(c4) or stream.el28_t
                stream.el29_pct = _num(c5) or stream.el29_pct
                stream.el29_t = _num(c6) or stream.el29_t
            mode = None
            cur_class = None
            continue

        # --- заголовок таблицы классов ---
        if nlabel.startswith("класс крупности"):
            mode = "size_table"
            cur_class = None
            continue

        # --- заголовок минералогического блока ---
        # признак: метка-класс + в колонках заголовок "Доля потерь ..."
        # (наличие "мкм" в метке необязательно — в файлах встречается и так)
        cls = _norm_class(label)
        is_min_header = cls is not None and (
            "доля потерь" in _norm(c3) or "доля потерь" in _norm(c5)
            or ("мкм" in _norm(label) and mode != "size_table")
        )
        if is_min_header:
            if stream is None:
                rep.warnings.append(f"строка {ridx+1}: минералогия вне потока")
                continue
            cur_class = next(
                (c for c in stream.size_classes if c.label == cls), None
            )
            if cur_class is None:
                cur_class = SizeClassBlock(label=cls)
                stream.size_classes.append(cur_class)
            mode = "minerals"
            continue

        # --- строки таблицы классов ---
        if mode == "size_table" and stream is not None:
            if nlabel.startswith("итого"):
                mode = None
                continue
            if cls is not None:
                stream.size_classes.append(SizeClassBlock(
                    label=cls,
                    share_pct=_num(c2),
                    el28_share_pct=_num(c3),
                    el28_t=_num(c4),
                    el29_share_pct=_num(c5),
                    el29_t=_num(c6),
                ))
            continue

        # --- строки минералогии ---
        if mode == "minerals" and cur_class is not None:
            if nlabel.startswith("итого извлекаемый металл"):
                if stream is not None:
                    stream.total_recoverable_el28_t_file = _num(c4)
                    stream.total_recoverable_el29_t_file = _num(c6)
                continue
            if nlabel.startswith("извлекаемый металл"):
                cur_class.recoverable_el28_t_file = _num(c4)
                cur_class.recoverable_el29_t_file = _num(c6)
                continue
            if nlabel.startswith(("не извлекаемый", "итого", "потери", "свободный слот")):
                continue
            canon = _canon_mineral(label)
            if canon:
                cur_class.minerals[canon] = MineralLoss(
                    mineral=canon,
                    el28_share_pct=_num(c3), el28_t=_num(c4),
                    el29_share_pct=_num(c5), el29_t=_num(c6),
                )
            continue

    # --- пост-обработка: пометить битые классы ---
    for s in rep.streams:
        for c in s.size_classes:
            has_min = any(
                any(_x is not None for _x in (m.el28_t, m.el29_t))
                for m in c.minerals.values()
            )
            if not has_min and c.el28_t is None and c.el29_t is None:
                rep.warnings.append(
                    f"поток '{s.name}', класс {c.label}: данные отсутствуют/биты (#REF!)"
                )
    return rep
