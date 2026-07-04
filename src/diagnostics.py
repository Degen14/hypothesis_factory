# -*- coding: utf-8 -*-
"""
Диагностика потерь металлов с хвостами.

Вход: TailingsReport (см. tailings_parser).
Выход: структурированная диагностика (JSON-сериализуемая):
  - суммарные извлекаемые потери по элементам/потокам
  - ранжированные "каналы потерь": (поток, класс крупности, минерал)
  - интерпретация каждого значимого канала по экспертным правилам
    (какая стадия процесса виновата и какие направления решений уместны)

Эта диагностика затем подаётся в LLM-генератор гипотез как факт-база.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

from tailings_parser import (
    TailingsReport, RECOVERABLE_MINERALS, ELEMENT_NAMES,
)

# ---------------------- классификация крупности ---------------------------

def _class_bounds(label: str) -> tuple[Optional[int], Optional[int]]:
    """'-125+71' -> (71, 125); '+125' -> (125, None); '-10' -> (None, 10)."""
    import re
    nums = re.findall(r"([+\-])(\d+)", label)
    lo = hi = None
    for sign, num in nums:
        n = int(num)
        if sign == "+":
            lo = n
        else:
            hi = n
    return lo, hi


def coarseness(label: str) -> str:
    """Категория крупности: coarse (>=71), middle (20..71), fine (<20)."""
    lo, hi = _class_bounds(label)
    ref = lo if lo is not None else (hi if hi is not None else 0)
    if ref >= 71:
        return "coarse"
    if ref >= 20:
        return "middle"
    return "fine"


COARSENESS_RU = {"coarse": "крупный", "middle": "средний", "fine": "тонкий"}

# ---------------------- экспертные правила ---------------------------------
# (канал потерь -> вероятная причина + направления решений).
# Основано на методичке кейса и классике флотационного обогащения.

RULES: list[dict] = [
    dict(
        mineral="Закрытый Pnt/Cp", coarseness={"coarse"},
        cause=("Недостаточное раскрытие: ценный минерал остаётся в сростках "
               "с породой в крупных классах — руда недоизмельчена либо "
               "крупные частицы проскакивают классификацию."),
        directions=[
            "доизмельчение крупного класса (отдельный цикл, дробилка гали)",
            "эффективность классификации: гидроциклоны (диаметр насадок), замена классификаторов, тонкое грохочение",
            "режим измельчения: геометрия футеровки, шаровая загрузка (диаметр/класс шаров), плотность пульпы",
            "контроль гранулометрии питания мельниц/после дробилок",
        ],
    ),
    dict(
        mineral="Закрытый Pnt/Cp", coarseness={"middle"},
        cause=("Сростки в средних классах: раскрытие неполное на второй "
               "стадии измельчения / циркулирующая нагрузка настроена неоптимально."),
        directions=[
            "донастройка гидроциклонов/классификаторов второй стадии",
            "стадиальность: вывод раскрытого концентрата, доизмельчение промпродукта",
            "магнитная сепарация целевого класса с доизмельчением в отдельном цикле",
        ],
    ),
    dict(
        mineral="Закрытый Pnt/Cp", coarseness={"fine"},
        cause=("Тонкая вкрапленность: даже в тонких классах минерал в сростках — "
               "предел текущей схемы раскрытия, требуется сверхтонкое измельчение "
               "или альтернативная технология."),
        directions=[
            "сверхтонкое доизмельчение (бисерные/вертикальные мельницы) хвостовых продуктов",
            "оценка целесообразности: баланс энергозатрат против извлекаемого металла",
        ],
    ),
    dict(
        mineral="Раскрытый Pnt/Cp", coarseness={"coarse"},
        cause=("Раскрытые крупные зёрна не флотируются: их масса превышает "
               "подъёмную силу пузырька — потери по крупности на флотации."),
        directions=[
            "флотация крупных частиц: увеличение времени/фронта флотации, аэрация",
            "flash-флотация в цикле измельчения",
            "контрольная классификация хвостов и возврат крупного класса в голову процесса",
            "реагентный режим: усиление собирателя для крупных зёрен",
        ],
    ),
    dict(
        mineral="Раскрытый Pnt/Cp", coarseness={"middle"},
        cause=("Раскрытый минерал флотационной крупности теряется — недофлотация: "
               "нехватка времени контакта, реагентного режима или фронта флотации."),
        directions=[
            "перераспределение фронта флотации, увеличение времени контрольных операций",
            "промежуточные контактные чаны перед контрольной флотацией",
            "оптимизация реагентного режима (собиратель/вспениватель/депрессоры), плотности пульпы",
        ],
    ),
    dict(
        mineral="Раскрытый Pnt/Cp", coarseness={"fine"},
        cause=("Потери раскрытых шламов: тонкие частицы плохо закрепляются на "
               "пузырьках, уносятся с потоком."),
        directions=[
            "реагентика для шламов: дозировка собирателя, флокулянты (селективная флокуляция)",
            "колонная флотация / аппараты с мелкопузырьковой аэрацией для тонких классов",
            "снижение переизмельчения: контроль плотности и циркулирующей нагрузки",
            "увеличение времени агитации (контактные чаны)",
        ],
    ),
    dict(
        mineral="Миллерит", coarseness={"coarse", "middle", "fine"},
        cause=("Потери никеля в миллерите: минерал извлекаем, но флотационные "
               "свойства отличаются от пентландита — стандартный режим его теряет."),
        directions=[
            "адаптация реагентного режима под миллерит (активаторы, pH)",
            "анализ точек потерь миллерита по схеме флотации",
        ],
    ),
]


def match_rule(mineral: str, coarse: str) -> Optional[dict]:
    for r in RULES:
        if r["mineral"] == mineral and coarse in r["coarseness"]:
            return r
    return None


# ---------------------------- диагностика ----------------------------------

@dataclass
class LossChannel:
    stream: str
    size_class: str
    coarseness: str
    mineral: str
    element: str            # 'el28' | 'el29'
    element_name: str
    tons: float
    pct_of_recoverable: float = 0.0   # доля от всех извлекаемых потерь элемента
    cause: Optional[str] = None
    directions: list[str] = field(default_factory=list)


@dataclass
class Diagnosis:
    source_file: str
    totals: dict = field(default_factory=dict)
    channels: list[LossChannel] = field(default_factory=list)
    summary_ru: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def diagnose(rep: TailingsReport, top_n: int = 12,
             min_pct: float = 3.0) -> Diagnosis:
    """Строит диагностику: каналы извлекаемых потерь + интерпретация."""
    diag = Diagnosis(source_file=rep.source_file, warnings=list(rep.warnings))

    # 0. Потоки для суммирования: сводный блок "отвальные" (= породные +
    #    пирротиновые) исключаем, чтобы не было двойного счёта.
    detail = [s for s in rep.streams if not s.is_combined]
    use_streams = detail if detail else rep.streams
    combined = [s for s in rep.streams if s.is_combined]

    # 1. Каналы потерь: только ИЗВЛЕКАЕМЫЕ минеральные формы
    channels: list[LossChannel] = []
    totals: dict[str, float] = {"el28": 0.0, "el29": 0.0}
    totals_all: dict[str, float] = {"el28": 0.0, "el29": 0.0}

    for s in use_streams:
        for c in s.size_classes:
            for el in ("el28", "el29"):
                for mname, m in c.minerals.items():
                    t = getattr(m, f"{el}_t")
                    if t is None or t <= 0:
                        continue
                    totals_all[el] += t
                    if mname not in RECOVERABLE_MINERALS[el]:
                        continue
                    totals[el] += t
                    channels.append(LossChannel(
                        stream=s.name, size_class=c.label,
                        coarseness=coarseness(c.label),
                        mineral=mname, element=el,
                        element_name=ELEMENT_NAMES[el], tons=round(t, 1),
                    ))

    # 2. Доли и интерпретация
    for ch in channels:
        tot = totals[ch.element]
        ch.pct_of_recoverable = round(100.0 * ch.tons / tot, 1) if tot else 0.0
        rule = match_rule(ch.mineral, ch.coarseness)
        if rule:
            ch.cause = rule["cause"]
            ch.directions = rule["directions"]

    channels.sort(key=lambda c: c.tons, reverse=True)
    diag.channels = [c for c in channels if c.pct_of_recoverable >= min_pct][:top_n]

    diag.totals = {
        "recoverable_el28_t": round(totals["el28"], 1),
        "recoverable_el29_t": round(totals["el29"], 1),
        "total_losses_el28_t": round(totals_all["el28"], 1),
        "total_losses_el29_t": round(totals_all["el29"], 1),
        "recoverable_share_el28_pct": round(100 * totals["el28"] / totals_all["el28"], 1) if totals_all["el28"] else None,
        "recoverable_share_el29_pct": round(100 * totals["el29"] / totals_all["el29"], 1) if totals_all["el29"] else None,
        "dump_tailings_smt": rep.dump_tailings_smt,
    }

    # 3. Кросс-валидация против контрольных строк файла
    for s in use_streams:
        for el, file_tot in (("el28", s.total_recoverable_el28_t_file),
                             ("el29", s.total_recoverable_el29_t_file)):
            if file_tot is None:
                continue
            calc = sum(
                c.recoverable_t(el) or 0.0 for c in s.size_classes
            )
            if file_tot and abs(calc - file_tot) / file_tot > 0.02:
                diag.warnings.append(
                    f"сверка [{s.name}/{el}]: расчёт {calc:,.0f} т vs файл "
                    f"{file_tot:,.0f} т (расхождение > 2%)"
                )
            else:
                diag.totals[f"crosscheck_{s.name}_{el}"] = "OK"
    # сводный блок, если есть — ещё одна сверка суммы потоков
    for cs in combined:
        for el, file_tot in (("el28", cs.total_recoverable_el28_t_file),
                             ("el29", cs.total_recoverable_el29_t_file)):
            if file_tot is None or not detail:
                continue
            calc = totals[el]
            if file_tot and abs(calc - file_tot) / file_tot > 0.05:
                diag.warnings.append(
                    f"сверка суммы потоков с блоком 'отвальные' [{el}]: "
                    f"{calc:,.0f} т vs {file_tot:,.0f} т"
                )

    diag.summary_ru = _summary_ru(rep, diag)
    return diag


def _fmt_t(x: Optional[float]) -> str:
    return f"{x:,.0f}".replace(",", " ") if x is not None else "н/д"


def _summary_ru(rep: TailingsReport, diag: Diagnosis) -> str:
    lines = []
    t = diag.totals
    lines.append(
        f"Потери с хвостами: {ELEMENT_NAMES['el28']} — {_fmt_t(t['total_losses_el28_t'])} т "
        f"(из них потенциально извлекаемо {_fmt_t(t['recoverable_el28_t'])} т, "
        f"{t['recoverable_share_el28_pct']}%); "
        f"{ELEMENT_NAMES['el29']} — {_fmt_t(t['total_losses_el29_t'])} т "
        f"(извлекаемо {_fmt_t(t['recoverable_el29_t'])} т, {t['recoverable_share_el29_pct']}%)."
    )
    lines.append("Главные каналы извлекаемых потерь:")
    for i, ch in enumerate(diag.channels[:6], 1):
        lines.append(
            f"  {i}. [{ch.element_name}] хвосты {ch.stream}, класс {ch.size_class} мкм "
            f"({COARSENESS_RU[ch.coarseness]}), {ch.mineral}: {_fmt_t(ch.tons)} т "
            f"({ch.pct_of_recoverable}% извлекаемых потерь элемента)."
        )
    return "\n".join(lines)


# ------------------------- текстовый отчёт ---------------------------------

def render_report(diag: Diagnosis) -> str:
    out = [f"ДИАГНОСТИКА ПОТЕРЬ — {diag.source_file}", "=" * 72, diag.summary_ru, ""]
    out.append("Интерпретация значимых каналов:")
    seen_causes = set()
    for ch in diag.channels:
        if not ch.cause:
            continue
        key = (ch.mineral, ch.coarseness)
        header = (f"- {ch.element_name}, {ch.stream}, {ch.size_class} мкм, {ch.mineral} "
                  f"({_fmt_t(ch.tons)} т, {ch.pct_of_recoverable}%)")
        out.append(header)
        if key not in seen_causes:
            out.append(f"    Причина: {ch.cause}")
            out.append(f"    Направления: " + "; ".join(ch.directions))
            seen_causes.add(key)
    if diag.warnings:
        out += ["", "Предупреждения по данным:"] + [f"  ! {w}" for w in diag.warnings]
    return "\n".join(out)


if __name__ == "__main__":
    import sys, json, glob
    from tailings_parser import parse_tailings_xlsx

    paths = sys.argv[1:] or sorted(glob.glob("data/*.xlsx"))
    for p in paths:
        rep = parse_tailings_xlsx(p)
        d = diagnose(rep)
        print(render_report(d))
        print()
        json_path = p.rsplit(".", 1)[0] + "_diagnosis.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(d.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"[json -> {json_path}]\n{'#' * 72}\n")
