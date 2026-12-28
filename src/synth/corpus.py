"""Corpus-backed & context-free OCR text generators for letters, digits, Latin, and Cyrillic."""

from __future__ import annotations

import functools
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


CORPUS_DIR = Path(__file__).resolve().parents[2] / "assets" / "corpus"

HARD_RU_CHARS = set("ёйщъыьэюяфжзЁЙЩЪЫЬЭЮЯФЖЗ")
# Unambiguous letters across fonts (excluding cross-script identical glyphs like A/А, O/О, C/С, P/Р, X/Х).
UNAMBIGUOUS_RU_UPPER = "БГДЖЗИЙЛПФЦЧШЩЪЫЬЭЮЯ"
UNAMBIGUOUS_RU_LOWER = "бвгджзийлмптфцчшщъыьэюя"
UNAMBIGUOUS_LAT_UPPER = "DFGJLQRSUVWZ"
UNAMBIGUOUS_LAT_LOWER = "bdfghjklmnqrstvwz"

FALLBACK_RU_WORDS = [
    "объект", "съёмка", "флюгер", "щётка", "экземпляр", "якорь", "цифра", "журнал",
    "чертёж", "контур", "масштаб", "шрифт", "индекс", "модуль", "пароль", "матрица",
]
FALLBACK_EN_WORDS = [
    "quartz", "vector", "matrix", "glyph", "signal", "cipher", "module", "packet",
    "kernel", "widget", "buffer", "syntax", "frame", "pixel", "anchor", "bridge",
]
FALLBACK_RU_SENTS = [
    "Оптическое распознавание символов преобразует изображения текста в машиночитаемый формат.",
    "Каждый символ кириллицы, латиницы и цифры должен читаться независимо от угла поворота листа.",
]
FALLBACK_EN_SENTS = [
    "Optical character recognition converts printed or photographed text into structured strings.",
    "Accurate glyph discrimination prevents language priors from hallucinating digits and codes.",
]

STAMPS = [
    "ОПЛАЧЕНО", "КОПИЯ ВЕРНА", "ПРОВЕРЕНО", "СРОЧНО", "ОРИГИНАЛ",
    "УТВЕРЖДЕНО", "ВЫДАНО", "APPROVED", "CONFIDENTIAL", "VERIFIED", "URGENT",
]


@dataclass(frozen=True)
class CorpusBank:
    ru_words: Tuple[str, ...]
    ru_hard_words: Tuple[str, ...]
    en_words: Tuple[str, ...]
    ru_sentences: Tuple[str, ...]
    en_sentences: Tuple[str, ...]


@functools.lru_cache(maxsize=1)
def load_corpus_bank(corpus_dir: Path = CORPUS_DIR) -> CorpusBank:
    """Load downloaded RU/EN vocabularies and Wikipedia sentences into memory once."""
    def _read_lines(name: str, fallback: List[str]) -> Tuple[str, ...]:
        path = corpus_dir / name
        if path.exists():
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return tuple(lines)
        return tuple(fallback)

    ru_w = _read_lines("ru_words.txt", FALLBACK_RU_WORDS)
    ru_hard = tuple(w for w in ru_w if any(ch in HARD_RU_CHARS for ch in w)) or ru_w
    en_w = _read_lines("en_words.txt", FALLBACK_EN_WORDS)
    ru_s = _read_lines("ru_sentences.txt", FALLBACK_RU_SENTS)
    en_s = _read_lines("en_sentences.txt", FALLBACK_EN_SENTS)
    return CorpusBank(
        ru_words=ru_w,
        ru_hard_words=ru_hard,
        en_words=en_w,
        ru_sentences=ru_s,
        en_sentences=en_s,
    )


@dataclass(frozen=True)
class DocumentContent:
    """Generated text/table content and ground truth."""

    task: str  # "text" or "table"
    title: str
    lines: List[str]
    table_rows: List[List[str]] | None = None

    @property
    def ground_truth(self) -> str:
        if self.table_rows is not None:
            return format_markdown_table(self.table_rows)
        parts = [self.title] if self.title else []
        parts.extend(self.lines)
        return "\n".join(parts)


def format_markdown_table(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    header = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in rows[0]) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join([header, sep, *body])


def _trim_to_word_boundary(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return cut if len(cut) >= 20 else text[:max_len]


PURE_SEPARATOR_RE = re.compile(r"^[-=.*_•—–·\s]{2,}$")


def is_pure_separator(text: str) -> bool:
    """Return True for pure punctuation/dash rule strings that must never become OCR GT."""
    stripped = text.strip()
    return not stripped or bool(PURE_SEPARATOR_RE.match(stripped))


def _fit_long_line(text: str, min_len: int = 30, max_len: int = 75) -> str:
    """Keep single-line string within [min_len, max_len] by trimming cleanly on boundaries."""
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    for sep in (" ", "/", "\\", "_", "-", ","):
        idx = clean.rfind(sep, min_len, max_len + 1)
        if idx >= min_len:
            trimmed = clean[:idx].rstrip(" ,;:-")
            if trimmed.count("`") % 2 == 1:
                trimmed = trimmed.replace("`", "")
            if min_len <= len(trimmed) <= max_len:
                return trimmed
    out = clean[:max_len].rstrip()
    if out.count("`") % 2 == 1:
        out = out.replace("`", "")
    return out


def _rand_case(rng: random.Random, word: str) -> str:
    r = rng.random()
    if r < 0.62:
        return word
    if r < 0.88:
        return word.capitalize()
    return word.upper()


def _pick_ru_word(rng: random.Random, bank: CorpusBank, prefer_hard: bool = False) -> str:
    pool = bank.ru_hard_words if (prefer_hard or rng.random() < 0.45) else bank.ru_words
    return rng.choice(pool)


def _pick_en_word(rng: random.Random, bank: CorpusBank) -> str:
    return rng.choice(bank.en_words)


def _make_script_code(rng: random.Random, script: str) -> str:
    """Build an unambiguous alphanumeric code in pure Cyrillic or pure Latin + digits."""
    if script == "ru":
        prefix = "".join(rng.choices(UNAMBIGUOUS_RU_UPPER, k=rng.randint(2, 4)))
        suffix = "".join(rng.choices(UNAMBIGUOUS_RU_LOWER + "0123456789", k=rng.randint(2, 4)))
    else:
        prefix = "".join(rng.choices(UNAMBIGUOUS_LAT_UPPER, k=rng.randint(2, 4)))
        suffix = "".join(rng.choices(UNAMBIGUOUS_LAT_LOWER + "0123456789", k=rng.randint(2, 4)))
    num = "".join(rng.choices("0123456789", k=rng.randint(3, 5)))
    sep = rng.choice(["-", "/", ".", ""])
    return f"{prefix}-{num}{sep}{suffix}"


def _make_number_or_metric(rng: random.Random) -> str:
    kind = rng.choice(["int", "float", "price", "date", "pct", "phone", "ip", "ver"])
    if kind == "int":
        return str(rng.randint(0, 999999))
    if kind == "float":
        return f"{rng.uniform(0.01, 980.0):.{rng.choice([1, 2, 3])}f}"
    if kind == "price":
        val = rng.randint(10, 85000)
        cur = rng.choice(["₽", "$", "€", "руб."])
        return f"{val}.{rng.randint(0, 99):02d} {cur}"
    if kind == "date":
        return f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(1998, 2029)}"
    if kind == "pct":
        return f"{rng.uniform(0.1, 99.9):.1f}%"
    if kind == "phone":
        return f"+7 ({rng.randint(900, 999)}) {rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}"
    if kind == "ip":
        return ".".join(str(rng.randint(1, 254)) for _ in range(4))
    return f"v{rng.randint(1, 9)}.{rng.randint(0, 29)}.{rng.randint(0, 99)}-{rng.choice(['rc1', 'beta', 'a2'])}"


def _make_random_title(rng: random.Random, bank: CorpusBank, lang: str = "mixed") -> str:
    if lang == "ru":
        words = [_pick_ru_word(rng, bank).capitalize() for _ in range(rng.randint(2, 4))]
    elif lang == "en":
        words = [_pick_en_word(rng, bank).capitalize() for _ in range(rng.randint(2, 4))]
    else:
        words = [
            _pick_ru_word(rng, bank).capitalize(),
            _pick_en_word(rng, bank).upper() if rng.random() < 0.5 else _pick_ru_word(rng, bank),
            _make_script_code(rng, rng.choice(["ru", "en"])),
        ]
    return " ".join(words)


def _generate_context_free_line(rng: random.Random, bank: CorpusBank) -> str:
    """Create a sequence of unrelated real RU/EN words, digits, and codes so context gives zero clues."""
    tokens: List[str] = []
    n_tokens = rng.randint(5, 9)
    for _ in range(n_tokens):
        r = rng.random()
        if r < 0.42:
            tokens.append(_rand_case(rng, _pick_ru_word(rng, bank, prefer_hard=True)))
        elif r < 0.68:
            tokens.append(_rand_case(rng, _pick_en_word(rng, bank)))
        elif r < 0.86:
            tokens.append(_make_number_or_metric(rng))
        else:
            tokens.append(_make_script_code(rng, rng.choice(["ru", "en"])))

        if rng.random() < 0.22:
            tokens[-1] += rng.choice([",", ";", ":", "."])
    return " ".join(tokens)


def _generate_glyph_contrast_lines(rng: random.Random, bank: CorpusBank) -> List[str]:
    """Generate lines packed with visually confusable digits, Latin/Cyrillic codes, and rare Cyrillic."""
    lines: List[str] = []
    for _ in range(rng.randint(3, 5)):
        kind = rng.random()
        if kind < 0.45:
            # Paired unambiguous Cyrillic vs Latin codes + confusable digit clusters.
            ru_c = _make_script_code(rng, "ru")
            en_c = _make_script_code(rng, "en")
            digits = "".join(rng.choices("0123456789", k=rng.randint(6, 10)))
            lines.append(f"{ru_c} | {en_c} | {digits}")
        elif kind < 0.75:
            # Confusable digits + unambiguous script tokens (0 vs O, 3 vs З, 1 vs l, 6 vs б, 8 vs В).
            pairs = [
                f"0{rng.randint(10,99)}O{rng.choice(UNAMBIGUOUS_LAT_UPPER)}",
                f"3З{rng.randint(10,99)}{rng.choice(UNAMBIGUOUS_RU_UPPER)}",
                f"1{rng.choice('lij')}{rng.randint(10,99)}{rng.choice(UNAMBIGUOUS_LAT_LOWER)}",
                f"6{rng.choice('бвг')}{rng.randint(10,99)}",
            ]
            rng.shuffle(pairs)
            lines.append(" / ".join(pairs[:3]))
        else:
            # Rare Cyrillic letter stream + numbers + English word.
            words = [_rand_case(rng, _pick_ru_word(rng, bank, prefer_hard=True)) for _ in range(3)]
            words.append(_pick_en_word(rng, bank))
            words.append(_make_number_or_metric(rng))
            lines.append(" ".join(words))
    return lines


def _make_long_prose_line(rng: random.Random, bank: CorpusBank) -> str:
    """Generate a realistic 32-74 char single-line RU/EN prose snippet."""
    use_en = rng.random() < 0.35
    pool = bank.en_sentences if use_en else bank.ru_sentences
    target = rng.randint(36, 74)
    for _ in range(6):
        sent = rng.choice(pool)
        if len(sent) >= 34:
            cand = _fit_long_line(sent, min_len=32, max_len=target)
            if 30 <= len(cand) <= 75:
                return cand
    words = [
        _rand_case(rng, _pick_en_word(rng, bank) if use_en else _pick_ru_word(rng, bank))
        for _ in range(6)
    ]
    return _fit_long_line(" ".join(words) + f" ({_make_number_or_metric(rng)})", min_len=30, max_len=74)


def _make_long_ide_or_log_line(rng: random.Random, bank: CorpusBank) -> str:
    """Generate a realistic 32-74 char IDE code, SQL, CLI, or worker log line."""
    w1 = _pick_en_word(rng, bank).lower()
    w2 = _pick_en_word(rng, bank).lower()
    w3 = _pick_en_word(rng, bank).lower()
    code = _make_script_code(rng, "en")
    kind = rng.choice(["log", "http", "python", "sql", "cli"])
    if kind == "log":
        ts = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
        lvl = rng.choice(["INFO", "WARN", "DEBUG", "ERROR"])
        line = f"[{ts}] {lvl} {w1}-{rng.randint(1, 9)} batch={rng.randint(16, 128)} ms={rng.uniform(1.2, 89.5):.1f}"
    elif kind == "http":
        method = rng.choice(["GET", "POST", "PUT", "PATCH"])
        status = rng.choice(["200 OK", "201 Created", "204 No Content", "429 Retry"])
        line = f"{method} /api/v2/{w1}/{rng.randint(100, 9999)}?limit={rng.randint(10, 64)} -> {status}"
    elif kind == "python":
        line = f"def {w1}_{w2}({w3}: str, max_len: int = {rng.choice([32, 48, 64])}) -> dict:"
    elif kind == "sql":
        line = f"SELECT id, {w1}, {w2} FROM {w3}_logs WHERE score >= {rng.uniform(0.5, 0.99):.2f};"
    else:
        line = f"$ python -m src.{w1} --config {w2}_{w3}.yml --tag {code}"
    return _fit_long_line(line, min_len=30, max_len=74)


def _make_long_ui_bar_line(rng: random.Random, bank: CorpusBank) -> str:
    """Generate a realistic 30-74 char UI status bar, search prompt, metric arrow, or timestamp."""
    ru_w = _pick_ru_word(rng, bank).capitalize()
    en_w = _pick_en_word(rng, bank).capitalize()
    code = _make_script_code(rng, rng.choice(["ru", "en"]))
    kind = rng.choice(["status", "prompt_en", "prompt_ru", "breadcrumb", "toast", "timer", "metric"])
    if kind == "status":
        line = f"UTF-8 | LF | Python 3.{rng.randint(10, 13)} | Ln {rng.randint(12, 980)}, Col {rng.randint(1, 64)} | {en_w}"
    elif kind == "prompt_en":
        line = f"Search {en_w.lower()}, files, or symbols ({rng.choice(['Ctrl+K', 'Ctrl+Shift+P', 'Alt+F'])})..."
    elif kind == "prompt_ru":
        line = f"Поиск: {ru_w.lower()}, {_pick_ru_word(rng, bank)}, коды {code}..."
    elif kind == "breadcrumb":
        line = f"{rng.choice(['Главная', 'Home'])} / {ru_w} / {en_w} / {code}"
    elif kind == "timer":
        hh, mm, ss = rng.randint(0, 29), rng.randint(0, 59), rng.randint(0, 59)
        line = f"Сессия {hh:02d}:{mm:02d}:{ss:02d} из 30:00:00 | ~{rng.randint(1, 11)}ч {rng.randint(1, 59):02d}м ({rng.randint(1, 45)}m ago)"
    elif kind == "metric":
        c1 = round(rng.uniform(0.35, 0.75), 4)
        c2 = round(max(0.05, c1 - rng.uniform(0.04, 0.25)), 4)
        a1 = round(rng.uniform(0.20, 0.55), 4)
        a2 = round(min(0.95, a1 + rng.uniform(0.08, 0.30)), 4)
        line = f"CER {c1:.4f} → {c2:.4f} | acc: {a1:.4f} → {a2:.4f} ({rng.randint(1, 30)}m ago)"
    else:
        line = f"Sync OK: {rng.randint(120, 4800)} items | {rng.uniform(4.2, 58.0):.1f} ms | v{rng.randint(1, 4)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}"
    return _fit_long_line(line, min_len=30, max_len=74)


_TECH_IDENTIFIERS: Tuple[str, ...] = (
    "TextSystem",
    "DBPostProcess",
    "run_eval.py",
    "render_sample",
    "eslav_dict.txt",
    "RecAug",
    "PPLCNetV3",
    "DetResizeForTest",
    "extract_line_crop",
    "mix_datasets",
)


def _make_mixed_tech_or_ui_line(rng: random.Random, bank: CorpusBank) -> str:
    """Generate mixed RU+EN technical prose, bullets, numbered items, inline code, and metric arrows."""
    ru1 = _pick_ru_word(rng, bank, prefer_hard=True)
    ru2 = _pick_ru_word(rng, bank)
    en1 = _pick_en_word(rng, bank).lower()
    sym1, sym2 = rng.sample(_TECH_IDENTIFIERS, k=2)
    hh, mm, ss = rng.randint(0, 29), rng.randint(0, 59), rng.randint(0, 59)
    kind = rng.choice(["inline_code", "bullet", "numbered", "arrow_metric", "timestamp_mix"])
    if kind == "inline_code":
        templates = (
            f"Логика склейки в `{sym1}` + наш `{sym2}` ({ru1})",
            f"Модуль `{sym1}` обновил `{en1}.yml` ~{rng.randint(1, 9)}ч {rng.randint(10, 59):02d}м",
            f"Проверка `{sym1}` и `{sym2}`: {ru1.capitalize()} без ошибок",
        )
        line = rng.choice(templates)
    elif kind == "bullet":
        line = f"• {ru1.capitalize()} в `{sym1}`: {rng.uniform(0.10, 0.99):.2f} ({rng.randint(1, 59)}m ago)"
    elif kind == "numbered":
        idx = rng.randint(1, 5)
        v1 = round(rng.uniform(0.30, 0.70), 4)
        v2 = round(max(0.05, v1 - rng.uniform(0.05, 0.25)), 4)
        line = f"{idx}. {ru1.capitalize()} {ru2} ({en1}): CER {v1:.4f} → {v2:.4f}"
    elif kind == "arrow_metric":
        v1 = round(rng.uniform(0.20, 0.65), 4)
        v2 = round(min(0.95, v1 + rng.uniform(0.10, 0.30)), 4)
        line = f"Этап `{sym1}`: acc {v1:.4f} → {v2:.4f} | {hh:02d}:{mm:02d}:{ss:02d}"
    else:
        line = f"Прогон {hh:02d}:{mm:02d}:{ss:02d} из 30:00:00 | `{sym1}` | ~{rng.randint(1, 8)}ч {rng.randint(1, 59):02d}м"
    return _fit_long_line(line, min_len=30, max_len=74)


def _make_long_file_path(rng: random.Random, bank: CorpusBank) -> str:
    """Generate a realistic 32-74 char Windows or POSIX file path."""
    w1 = _pick_en_word(rng, bank).lower()
    w2 = _pick_en_word(rng, bank).lower()
    w3 = _pick_en_word(rng, bank).lower()
    ext = rng.choice(["py", "json", "yml", "log", "csv", "txt", "png"])
    if rng.random() < 0.5:
        drive = rng.choice(["C", "D", "E"])
        user = rng.choice(["admin", "worker", "build", "operator"])
        path = f"{drive}:\\Users\\{user}\\projects\\{w1}\\{w2}_{w3}_v{rng.randint(1, 9)}.{ext}"
    else:
        root = rng.choice(["/var/log", "/opt/services", "/home/dev/workspace", "src/modules"])
        path = f"{root}/{w1}/{w2}_{rng.randint(2024, 2026)}_{w3}.{ext}"
    return _fit_long_line(path, min_len=30, max_len=74)


def _make_long_numeric_special_line(rng: random.Random, bank: CorpusBank) -> str:
    """Generate a realistic 30-74 char numbers + special characters + bilingual mix."""
    ru_c = _make_script_code(rng, "ru")
    en_c = _make_script_code(rng, "en")
    ru_w = _pick_ru_word(rng, bank, prefer_hard=True).capitalize()
    kind = rng.choice(["telemetry", "invoice_mix", "env_hash", "coords"])
    if kind == "telemetry":
        line = (
            f"CPU {rng.uniform(8.1, 96.4):.1f}% | RAM {rng.uniform(2.1, 31.8):.1f}/32.0 GB"
            f" | {rng.randint(10, 250)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}:8080"
        )
    elif kind == "invoice_mix":
        line = f"№ {rng.randint(1000, 99999)}/{en_c} | {ru_w}: {rng.randint(120, 48500)}.{rng.randint(0, 99):02d} ₽ ({rng.uniform(1.0, 20.0):.1f}%)"
    elif kind == "env_hash":
        hhex = "".join(rng.choices("0123456789abcdef", k=8))
        line = f"MAX_LEN=64 LR={rng.uniform(1.1, 8.9):.1f}e-4 CODE={ru_c}/{en_c} SHA={hhex}"
    else:
        line = f"+7 ({rng.randint(900, 999)}) {rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(10, 99)} | {ru_c} & {en_c} [{rng.randint(100, 999)}]"
    return _fit_long_line(line, min_len=30, max_len=74)


def generate_long_lines(rng: random.Random, count: int = 10) -> List[str]:
    """Generate `count` realistic 30-75 char single-line strings across 6 diverse domains."""
    bank = load_corpus_bank()
    generators = (
        _make_long_prose_line,
        _make_long_ide_or_log_line,
        _make_long_ui_bar_line,
        _make_long_file_path,
        _make_long_numeric_special_line,
        _make_mixed_tech_or_ui_line,
    )
    out: List[str] = []
    for i in range(count):
        fn = generators[i % len(generators)] if i < len(generators) else rng.choice(generators)
        out.append(fn(rng, bank))
    return out


def generate_ui_sidebar_items(rng: random.Random, count: int = 5) -> List[str]:
    """Generate concise realistic sidebar/menu/action labels for UI mockups."""
    bank = load_corpus_bank()
    presets = [
        "Explorer", "Search Files", "Settings", "Notifications", "Saved Filters",
        "Export Report", "Run Pipeline", "System Logs", "Overview", "Billing",
        "Restart to Update →", "Conversations >",
        "Проекты", "Настройки", "Поиск в базе", "Фильтры", "Отчёты PDF",
        "Мониторинг", "Задачи", "Профиль v2", "Журнал событий", "Экспорт CSV",
    ]
    chosen = rng.sample(presets, k=min(count, len(presets)))
    if len(chosen) >= 2 and rng.random() < 0.45:
        chosen[-1] = f"{_pick_ru_word(rng, bank).capitalize()} ({rng.randint(2, 48)})"
    return chosen


def generate_ide_chrome_items(rng: random.Random) -> Tuple[List[str], List[str], str]:
    """Generate tab names, file-tree items, and a 32-74 char status bar string for IDE/terminal scenes."""
    bank = load_corpus_bank()
    w1, w2, w3 = (_pick_en_word(rng, bank).lower() for _ in range(3))
    tabs = [
        f"{w1}.py",
        f"{w2}_config.yml",
        f"{w3}.log",
    ]
    files = [
        f"src/{w1}",
        f"{w1}_runner.py",
        f"{w2}_metrics.json",
        f"test_{w3}.py",
        "README.md",
    ]
    status = _make_long_ui_bar_line(rng, bank)
    return tabs, files, status


def generate_paragraph_doc(rng: random.Random) -> DocumentContent:
    """Mix natural Wikipedia prose, context-free dictionary streams, and glyph-contrast drills."""
    bank = load_corpus_bank()
    mode = rng.choices(["natural", "context_free", "glyph_drill"], weights=[0.40, 0.35, 0.25], k=1)[0]

    if mode == "natural":
        use_en = rng.random() < 0.30
        pool = bank.en_sentences if use_en else bank.ru_sentences
        count = rng.randint(2, min(4, len(pool)))
        raw_lines = rng.sample(pool, k=count)
        lines = [
            _fit_long_line(ln, min_len=34, max_len=74) if rng.random() < 0.55 else ln
            for ln in raw_lines
        ]
        # Occasionally inject one bilingual/numeric or bullet/tech line so natural prose tests mixed scripts/digits.
        if rng.random() < 0.55:
            lines.append(
                _make_mixed_tech_or_ui_line(rng, bank)
                if rng.random() < 0.45
                else _make_long_numeric_special_line(rng, bank)
            )
        lines = [ln for ln in lines if not is_pure_separator(ln)]
        title = _make_random_title(rng, bank, lang="en" if use_en else "ru")
        return DocumentContent(task="text", title=title, lines=lines)

    if mode == "context_free":
        lines = [_generate_context_free_line(rng, bank) for _ in range(rng.randint(3, 5))]
        if rng.random() < 0.5:
            lines.append(_make_long_numeric_special_line(rng, bank))
        title = _make_random_title(rng, bank, lang="mixed")
        return DocumentContent(task="text", title=title, lines=lines)

    lines = _generate_glyph_contrast_lines(rng, bank)
    title = f"{_make_script_code(rng, 'ru')} // {_make_script_code(rng, 'en')}"
    return DocumentContent(task="text", title=title, lines=lines)


def generate_invoice_doc(rng: random.Random) -> DocumentContent:
    """Generate dynamic structured financial/inventory lines without fixed item repetition."""
    bank = load_corpus_bank()
    doc_no = f"№ {rng.randint(100, 99999)}-{rng.choice(list(UNAMBIGUOUS_RU_UPPER))}/{rng.randint(20, 29)}"
    date_str = f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2020, 2027)}"
    company = f'{rng.choice(["ООО", "АО", "ИП"])} "{_pick_ru_word(rng, bank).capitalize()}-{_pick_en_word(rng, bank).upper()}"'
    inn = "".join(str(rng.randint(0, 9)) for _ in range(10))

    lines = [f"{company}", f"ИНН: {inn} | {date_str}"]
    total = 0
    for idx in range(1, rng.randint(3, 5)):
        item = f"{_pick_ru_word(rng, bank).capitalize()} {_make_script_code(rng, rng.choice(['ru', 'en']))}"
        unit = rng.choice(["шт.", "кг", "м", "уп.", "ед."])
        qty = rng.randint(1, 19)
        price = rng.randint(50, 15000)
        cost = qty * price
        total += cost
        lines.append(f"{idx}. {item} — {qty} {unit} × {price} ₽ = {cost} ₽")

    lines.append(f"Итого: {total} ₽ (НДС 20%: {total * 20 / 120:.2f} ₽)")
    return DocumentContent(task="text", title=f"ДОКУМЕНТ {doc_no}", lines=lines)


def generate_label_doc(rng: random.Random) -> DocumentContent:
    """Generate dynamic shipping/product labels rich in mixed Cyrillic, Latin, and digits."""
    bank = load_corpus_bank()
    code_en = _make_script_code(rng, "en")
    code_ru = _make_script_code(rng, "ru")
    lines = [
        f"ID: {code_en} / {code_ru}",
        f"{_pick_ru_word(rng, bank).capitalize()} ({_pick_en_word(rng, bank)})",
        f"Вес: {rng.uniform(0.25, 195.0):.2f} кг | Кол-во: {rng.randint(1, 500)}",
        f"Дата: {rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2021, 2027)} | #{rng.randint(100000, 999999)}",
    ]
    return DocumentContent(task="text", title=f"МАРКИРОВКА {code_en}", lines=lines)


def generate_table_doc(rng: random.Random) -> DocumentContent:
    """Generate diverse dynamic tables mixing Cyrillic, Latin codes, ints, floats, and dates."""
    bank = load_corpus_bank()
    headers = rng.choice(
        [
            ["Позиция", "Код", "Ед.", "Кол-во", "Сумма, ₽"],
            ["Объект", "ID", "Статус", "Значение", "Дата"],
            ["Name", "Параметр", "Min", "Max", "Score"],
        ]
    )
    rows: List[List[str]] = [headers]
    for _ in range(rng.randint(3, 5)):
        col0 = _rand_case(rng, _pick_ru_word(rng, bank, prefer_hard=True))
        col1 = _make_script_code(rng, rng.choice(["ru", "en"]))
        col2 = rng.choice(["шт.", "кг", "м", "OK", "ERR", _pick_en_word(rng, bank)])
        col3 = str(rng.randint(1, 999)) if rng.random() < 0.5 else f"{rng.uniform(0.5, 99.9):.2f}"
        col4 = rng.choice(
            [
                str(rng.randint(100, 99900)),
                f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.2026",
                f"{rng.uniform(1.0, 99.9):.1f}%",
            ]
        )
        rows.append([col0, col1, col2, col3, col4])
    return DocumentContent(task="table", title="", lines=[], table_rows=rows)


def generate_game_hud_doc(rng: random.Random) -> DocumentContent:
    """Generate varied game HUD / dialogue / quest strings from live RU+EN dictionaries."""
    bank = load_corpus_bank()
    title = _make_random_title(rng, bank, lang=rng.choice(["ru", "en", "mixed"]))
    if rng.random() < 0.45:
        lines = [
            f"{_pick_ru_word(rng, bank).capitalize()}: {rng.randint(1, 999)}/{rng.randint(100, 999)} | LVL {rng.randint(1, 99)}",
            f"ID: {_make_script_code(rng, 'en')} | {_pick_en_word(rng, bank).upper()} +{rng.randint(5, 250)}%",
            f"[{rng.choice(list(UNAMBIGUOUS_LAT_UPPER))}] {_pick_ru_word(rng, bank).capitalize()}  [ESC] {_pick_en_word(rng, bank).capitalize()}",
        ]
    else:
        sent = rng.choice(bank.ru_sentences if rng.random() < 0.7 else bank.en_sentences)
        lines = [
            _trim_to_word_boundary(sent, 135),
            f"{_pick_ru_word(rng, bank).upper()}: {rng.randint(100, 999999)} | 0{rng.randint(1,9)}:{rng.randint(10,59)}",
        ]
    return DocumentContent(task="text", title=title, lines=lines)


def generate_web_ui_doc(rng: random.Random) -> DocumentContent:
    """Generate varied web cards mixing RU/EN prose, inline-code UI spans, bullets, arrows, and timestamps."""
    bank = load_corpus_bank()
    use_en = rng.random() < 0.28
    pool = bank.en_sentences if use_en else bank.ru_sentences
    raw_lines = rng.sample(pool, k=2)
    lines = [
        _fit_long_line(ln, min_len=34, max_len=74) if rng.random() < 0.65 else ln
        for ln in raw_lines
    ]
    lines.append(_make_mixed_tech_or_ui_line(rng, bank))
    if rng.random() < 0.65:
        lines.append(_make_mixed_tech_or_ui_line(rng, bank) if rng.random() < 0.50 else _make_long_ui_bar_line(rng, bank))
    if rng.random() < 0.55:
        lines.append(
            _make_long_file_path(rng, bank)
            if rng.random() < 0.45
            else _make_long_numeric_special_line(rng, bank)
        )
    lines = [ln for ln in lines if not is_pure_separator(ln)]
    return DocumentContent(task="text", title=_make_random_title(rng, bank, lang="en" if use_en else "ru"), lines=lines)


def generate_terminal_doc(rng: random.Random) -> DocumentContent:
    """Generate realistic 30-75 char CLI/code/log/path/JSON lines for terminal and IDE scenes."""
    bank = load_corpus_bank()
    w1, w2, w3 = (_pick_en_word(rng, bank) for _ in range(3))
    code = _make_script_code(rng, "en")
    variant = rng.choice(["python", "cli_log", "json", "paths_and_logs"])
    if variant == "python":
        lines = [
            _make_long_ide_or_log_line(rng, bank),
            f'    token = "{code}"  # {_pick_ru_word(rng, bank)} v{rng.randint(1, 9)}.{rng.randint(0, 9)}',
            f"    cfg_path = '{_make_long_file_path(rng, bank)}'",
            f"    return f'{{token}}:{{{w3}}}:{{{rng.uniform(0.01, 99.9):.3f}}}'",
        ]
        return DocumentContent(task="text", title=f"{w1}_{w2}.py", lines=lines)
    if variant == "cli_log":
        lines = [
            _make_long_ide_or_log_line(rng, bank),
            _make_long_ide_or_log_line(rng, bank),
            _make_long_file_path(rng, bank),
            _make_long_numeric_special_line(rng, bank),
        ]
        return DocumentContent(task="text", title=f"bash — {w1}-{w2}", lines=lines)
    if variant == "paths_and_logs":
        lines = [
            _make_long_file_path(rng, bank),
            _make_long_ide_or_log_line(rng, bank),
            _make_long_ui_bar_line(rng, bank),
            _make_mixed_tech_or_ui_line(rng, bank).replace("`", ""),
        ]
        return DocumentContent(task="text", title=f"logs — {w3}.log", lines=lines)
    lines = [
        f'  "service": "{w1}-{w2}-worker-{rng.randint(1, 16)}",',
        f'  "endpoint": "/api/v2/{w3}/{code}?max_len=64",',
        f'  "config_path": "{_make_long_file_path(rng, bank)}",',
        f'  "metrics": "latency={rng.uniform(1.2, 450.0):.2f}ms, tag={_pick_ru_word(rng, bank)}"',
    ]
    return DocumentContent(task="text", title=f"{w3}_config.json", lines=lines)


def generate_receipt_doc(rng: random.Random) -> DocumentContent:
    """Generate authentic Russian cash-register receipts without pure dash-separator GT lines."""
    bank = load_corpus_bank()
    org = f'ООО "{_pick_ru_word(rng, bank).capitalize()}"'
    sno = rng.choice(["УСН доход", "ОСН", "УСН Д-Р", "ПСН"])
    dt = (
        f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2022, 2027)} "
        f"{rng.randint(8, 22):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
    )
    lines = [
        org,
        f"ПРИХОД | ЧЕК #{rng.randint(1000, 99999)} | {_make_script_code(rng, 'ru')}",
        f"{dt} | СНО: {sno}",
    ]
    total = 0.0
    for idx in range(1, rng.randint(3, 5)):
        item = f"{_pick_ru_word(rng, bank).capitalize()} {_pick_en_word(rng, bank) if rng.random() < 0.35 else ''}".strip()
        qty = rng.randint(1, 6)
        price = round(rng.uniform(25.0, 2900.0), 2)
        sub = round(qty * price, 2)
        total += sub
        lines.append(f"{idx}. {item}")
        lines.append(f"  {qty} x {price:.2f} = {sub:.2f}")
    pay_mode = rng.choice(["БЕЗНАЛИЧНЫМИ", "НАЛИЧНЫМИ"])
    lines.extend(
        [
            f"ИТОГО: {total:.2f} ₽",
            f"{pay_mode}: {total:.2f} ₽",
            f"ФН {rng.randint(10000000, 99999999)} ФД {rng.randint(1000, 9999)} ФП {rng.randint(100000000, 999999999)}",
        ]
    )
    title = rng.choice(["КАССОВЫЙ ЧЕК", f"КАССОВЫЙ ЧЕК № {rng.randint(100, 9999)}"])
    return DocumentContent(task="text", title=title, lines=lines)


def generate_messenger_doc(rng: random.Random) -> DocumentContent:
    """Generate dynamic messenger bubbles mixing real sentences, inline code, timestamps, and codes."""
    bank = load_corpus_bank()
    hh, mm = rng.randint(0, 23), rng.randint(10, 59)
    s1 = _make_mixed_tech_or_ui_line(rng, bank) if rng.random() < 0.45 else rng.choice(bank.ru_sentences)
    s2 = _generate_context_free_line(rng, bank) if rng.random() < 0.35 else rng.choice(bank.ru_sentences)
    ts1 = rng.choice([f"{hh:02d}:{mm:02d}", f"{rng.randint(1, 59)}m ago"])
    ts2 = rng.choice([f"{hh:02d}:{(mm + 3) % 60:02d}", f"~{rng.randint(1, 6)}ч {rng.randint(1, 59):02d}м"])
    lines = [
        f"{_pick_ru_word(rng, bank).capitalize()} ({ts1}):",
        _trim_to_word_boundary(s1, 125),
        f"{_pick_en_word(rng, bank).capitalize()} ({ts2}):",
        f"{_trim_to_word_boundary(s2, 115)} [{_make_script_code(rng, 'en')}]",
    ]
    return DocumentContent(task="text", title=_make_random_title(rng, bank, lang="ru"), lines=lines)


def generate_stamp_text(rng: random.Random) -> str:
    stamp = rng.choice(STAMPS)
    if rng.random() < 0.55:
        return f"{stamp} {rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2021, 2027)}"
    return f"{stamp} #{rng.randint(10, 999)}"


def generate_game_3d_texts(rng: random.Random, count: int = 10) -> List[str]:
    """Generate varied short random text strings (RU/EN words, numbers, codes, symbols) for 3D shape scenes."""
    bank = load_corpus_bank()
    symbols = ("+", "-", "#", "№", "%", "@", "/", ":", "*", "!", "?")
    items: List[str] = []
    for _ in range(count):
        kind = rng.random()
        if kind < 0.22:
            # Pure random RU + EN words with varied casing
            w1 = _rand_case(rng, _pick_ru_word(rng, bank, prefer_hard=(rng.random() < 0.5)))
            w2 = _rand_case(rng, _pick_en_word(rng, bank))
            items.append(f"{w1} {w2}" if rng.random() < 0.7 else w1)
        elif kind < 0.42:
            # Unambiguous script code + symbol + digits
            sym = rng.choice(symbols)
            code = _make_script_code(rng, rng.choice(["ru", "en"]))
            items.append(f"{sym}{code}" if rng.random() < 0.5 else f"{code} {sym}{rng.randint(10, 999)}")
        elif kind < 0.60:
            # Metric / game stat / price / version token
            w = _rand_case(rng, _pick_ru_word(rng, bank) if rng.random() < 0.55 else _pick_en_word(rng, bank))
            items.append(f"{w}: {_make_number_or_metric(rng)}")
        elif kind < 0.80:
            # Short fragment of random RU or EN words
            parts = [
                _rand_case(rng, _pick_ru_word(rng, bank) if rng.random() < 0.6 else _pick_en_word(rng, bank))
                for _ in range(rng.randint(2, 4))
            ]
            items.append(" ".join(parts))
        else:
            # Random keyboard/cyrillic/latin/digit mix with special chars (zero semantic prior!)
            ru_ch = rng.choices("БГДЖЗИЙЛПФЦЧШЩЪЫЬЭЮЯбвгджзийлмптфцчшщъыьэюя", k=rng.randint(2, 4))
            lat_ch = rng.choices("DFGJLQRSUVWZbdfghjklmnqrstvwz0123456789", k=rng.randint(3, 5))
            sym = rng.choice(["#", "№", "$", "%", "@", "&", "/", "+"])
            tok = "".join(ru_ch) + sym + "".join(lat_ch)
            items.append(tok)
    return items
