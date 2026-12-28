"""Fetch clean open Russian & English vocabularies and Wikipedia prose into assets/corpus/."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple


RU_WORD_RE = re.compile(r"^[а-яёА-ЯЁ-]{2,20}$")
EN_WORD_RE = re.compile(r"^[a-zA-Z]{2,18}$")

# Strictly allow Cyrillic, Latin, digits, and standard punctuation drawable by our fonts.
ALLOWED_SENTENCE_RE = re.compile(r"^[А-Яа-яЁёA-Za-z0-9\s.,:;!?\"'«»\-—–()/%№₽$€+*=@#&]+$")
HARD_RU_CHARS = set("ёйщъыьэюяфжзЁЙЩЪЫЬЭЮЯФЖЗ")

BAD_WORDS: Dict[str, Tuple[str, ...]] = {
    "en": (
        "fuck", "motherfuck", "shit", "bullshit", "bitch", "asshole", "dick", "cock",
        "pussy", "pussies", "cunt", "slut", "whore", "porn", "porno", "sex", "sexy",
        "sexual", "nazi", "neonazi", "rape", "rapist", "raping", "bastard", "damn", "nigga",
        "nigger", "fag", "faggot", "retard", "tranny", "dyke", "kike", "chink",
        "spic", "wetback", "wank", "wanker", "bollocks", "bugger", "twat", "prick",
        "tits", "titty", "titties", "boob", "boobs", "boobies", "penis", "vagina",
        "vaginal", "cum", "jizz", "blowjob", "handjob", "dildo", "anal", "erotic",
        "orgasm", "incest", "pedophil", "prostitut", "hooker", "brothel", "crap",
        "crappy", "piss", "douche", "jackass", "skank", "milf", "horny", "boner",
        "clit", "scrotum", "testicle", "scumbag", "ass", "asses",
        "hitler", "goebbels", "goering", "himmler", "mussolini", "stalin",
        "fascism", "fascist", "isis", "terror", "terrorist", "terrorism",
        "holocaust", "genocide", "swastika", "gestapo", "qaeda", "taliban",
        "jihad", "extremist", "extremism", "racist", "racism", "antisemit",
        "reich", "kkk", "aryan",
    ),
    "ru": (
        "бля", "блять", "бляд", "хуй", "хуе", "хуя", "хуи", "охуе", "поху", "пизд",
        "еба", "ёб", "ебл", "уеб", "уёб", "заеб", "выеб", "наеб", "съеб", "сука",
        "суки", "сучк", "сукин", "мудак", "мудил", "мудо", "херн", "херов", "гандон",
        "гондон", "шлюх", "шлюш", "проститут", "проституц", "порно", "секс", "жоп",
        "засран", "сран", "говн", "дерьм", "залуп", "минет", "дроч", "анал", "оргазм",
        "педик", "пидор", "пидар", "жид", "жидов", "хач", "чурк", "нигг", "нацист",
        "нацизм", "неонаци", "изнасил", "мраз", "сволоч", "урод", "падл", "тварь", "дебил",
        "идиот", "придур",
        "гитлер", "геббельс", "геринг", "гимлер", "гиммлер", "муссолини", "сталин",
        "террор", "террорист", "терроризм", "фашист", "фашизм", "антифашист",
        "холокост", "геноцид", "свастик", "гестапо", "джихад", "шахид", "игил",
        "талиб", "алькаид", "антисемит", "расист", "расизм", "экстремист",
        "экстремизм", "рейх",
    ),
}

BLOCKED_SUBSTRINGS: Dict[str, Tuple[str, ...]] = {
    "en": (
        "hitler", "goebbels", "goering", "himmler", "mussolini", "stalin",
        "fascis", "neonazi", "terroris", "holocaust", "genocid", "swastik",
        "gestapo", "qaeda", "taliban", "jihad", "extremis", "racis", "antisemit",
    ),
    "ru": (
        "бляд", "блять", "хуй", "хуе", "хуя", "хуи", "пизд", "еба", "ёб", "ебл",
        "сука", "суки", "сучк", "сукин",
        "гитлер", "геббельс", "геринг", "гиммлер", "гимлер", "муссолини",
        "фашист", "фашизм", "нацист", "нацизм", "неонаци", "холокост",
        "геноцид", "свастик", "гестапо", "террорист", "терроризм",
        "экстремист", "экстремизм", "антисемит", "алькаид",
    ),
}

_EN_SAFE_STEMS = (
    "fuck", "motherfuck", "shit", "bullshit", "bitch", "asshole", "cunt", "slut",
    "whore", "porn", "nazi", "bastard", "nigg", "faggot", "retard", "tranny",
    "wank", "bollocks", "bugger", "twat", "penis", "vagina", "dildo", "erotic",
    "orgasm", "incest", "pedophil", "prostitut", "hooker", "brothel", "douche",
    "jackass", "scumbag", "skank", "scrotum", "testicle", "blowjob", "handjob",
    *BLOCKED_SUBSTRINGS["en"],
)
_EN_EXACT_OR_INFLECTED = (
    "ass", "asses", "boob", "boobs", "boobies", "boner", "boners", "clit",
    "cock", "cocks", "crap", "craps", "crappy", "cum", "cumming", "damn",
    "damned", "dick", "dicks", "dickhead", "dyke", "dykes", "fag", "fags",
    "horny", "jizz", "kike", "kikes", "milf", "piss", "pissed", "pisses",
    "pissing", "prick", "pricks", "pussy", "pussies", "rape", "raped", "rapes",
    "raping", "rapist", "rapists", "sex", "sexy", "sexual", "sexually",
    "sexism", "sexist", "spic", "spics", "tit", "tits", "titty", "titties",
    "wetback", "anal", "isis", "terror", "terrors", "reich", "kkk", "aryan", "aryans",
)
_EN_BLOCKED_RE = re.compile(
    r"^(?:"
    + "|".join(f"{s}.*" for s in _EN_SAFE_STEMS)
    + "|"
    + "|".join(_EN_EXACT_OR_INFLECTED)
    + r")$"
)

_RU_PREFIX_STEMS = (
    "гандон", "гондон", "шлюх", "шлюш", "проститут", "проституц", "порно", "секс",
    "жоп", "засран", "сран", "говн", "дерьм", "залуп", "минет", "дроч", "оргазм",
    "педик", "пидор", "пидар", "нигг", "нацист", "нацизм", "изнасил", "мраз",
    "сволоч", "падл", "тварь", "дебил", "идиот", "придур", "мудак", "мудил", "мудо",
    "сталин", "террор", "джихад", "шахид", "талиб", "расист", "расизм",
)
_RU_SUBSTR_STEMS = BLOCKED_SUBSTRINGS["ru"]
_RU_EXACT_OR_INFLECTED = (
    r"бля",
    r"хер(?:ня|нёй|ню|ни|овый|ово|овая|овое|ом|а|у)?",
    r"анал(?:ьный|ьного|ьному|ьным|ьном|ьная|ьное|ьные|а|ом)?",
    r"жид(?:ы|а|у|ом|е|ов|овка|овки|овский)?",
    r"хач(?:и|а|у|ей|ик|ики)?",
    r"чурк(?:а|и|у|ой|е|ок)?",
    r"урод(?:ы|а|ов|у|ом|е|ина|ины|ливый|ливая|ливое)?",
    r"игил(?:а|у|ом|е)?",
    r"(?:третий)?рейх(?:а|у|ом|е|стаг\w*)?",
)
_RU_BLOCKED_RE = re.compile(
    r"^(?:"
    + "|".join(f".*{s}.*" for s in _RU_SUBSTR_STEMS)
    + "|"
    + "|".join(f"{s}.*" for s in _RU_PREFIX_STEMS)
    + "|"
    + "|".join(_RU_EXACT_OR_INFLECTED)
    + r")$"
)


def _is_clean_word(word: str, lang: str) -> bool:
    low = word.strip().lower()
    if not low:
        return False
    if lang == "en":
        return not bool(_EN_BLOCKED_RE.match(low))
    return not bool(_RU_BLOCKED_RE.match(low))


def _is_clean_sentence(sentence: str, lang: str) -> bool:
    tokens = re.findall(r"[A-Za-zА-Яа-яЁё]+", sentence.lower())
    return all(_is_clean_word(tok, lang) for tok in tokens)


def _get(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "OmniOrientOCR/1.0 (https://example.org; dataset-builder)"},
    )
    return urllib.request.urlopen(req, timeout=10).read().decode("utf-8", errors="ignore")


def fetch_ru_words(limit: int = 25000) -> List[str]:
    freq_raw = _get(
        "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/ru/ru_50k.txt"
    )
    seen: Set[str] = set()
    words: List[str] = []

    for line in freq_raw.splitlines():
        token = line.split(" ")[0].strip()
        if not RU_WORD_RE.match(token) or token.startswith("-") or token.endswith("-"):
            continue
        low = token.lower()
        if low not in seen and _is_clean_word(low, "ru"):
            seen.add(low)
            words.append(low)
        if len(words) >= int(limit * 0.75):
            break

    # Supplement with rich Cyrillic nouns (especially words with ё, щ, ъ, э, ю, я, ф, ж).
    nouns_raw = _get("https://raw.githubusercontent.com/Harrix/Russian-Nouns/main/dist/russian_nouns.txt")
    hard_nouns: List[str] = []
    other_nouns: List[str] = []
    for line in nouns_raw.splitlines():
        token = line.strip()
        if not RU_WORD_RE.match(token) or token.startswith("-") or token.endswith("-"):
            continue
        low = token.lower()
        if low in seen or not _is_clean_word(low, "ru"):
            continue
        if any(ch in HARD_RU_CHARS for ch in low):
            hard_nouns.append(low)
        else:
            other_nouns.append(low)

    for w in hard_nouns + other_nouns:
        if len(words) >= limit:
            break
        if w not in seen:
            seen.add(w)
            words.append(w)

    return words


def fetch_en_words(limit: int = 20000) -> List[str]:
    freq_raw = _get(
        "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/en/en_50k.txt"
    )
    seen: Set[str] = set()
    words: List[str] = []
    for line in freq_raw.splitlines():
        token = line.split(" ")[0].strip()
        if not EN_WORD_RE.match(token):
            continue
        low = token.lower()
        if low not in seen and _is_clean_word(low, "en"):
            seen.add(low)
            words.append(low)
        if len(words) >= limit:
            break
    return words


def _clean_wiki_extract(text: str, lang: str = "ru") -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\(\s*[,;:\s]*\)", "", text)
    raw_parts = re.split(r"(?<=[.!?])\s+", text)
    merged: List[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if merged and re.search(r"(?:\b[А-ЯЁA-Z]|\bим|\bул|\bг|\bсм|\bтыс|\bмлн|\bмлрд|\bруб|\bт\.д)\.$", merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)

    out: List[str] = []
    for s in merged:
        if not (40 <= len(s) <= 210):
            continue
        if re.search(r"(?:\b[А-ЯЁA-Z]|\bим|\bтыс|\bмлн|\bмлрд)\.$", s):
            continue
        if not ALLOWED_SENTENCE_RE.match(s):
            continue
        if s.count("(") != s.count(")"):
            continue
        if not _is_clean_sentence(s, lang):
            continue
        out.append(s)
    return out


def _fetch_wiki_batch(lang: str) -> List[str]:
    url = (
        f"https://{lang}.wikipedia.org/w/api.php?"
        "action=query&generator=random&grnnamespace=0&grnlimit=20&"
        "prop=extracts&exintro=1&explaintext=1&format=json"
    )
    try:
        data = json.loads(_get(url))
    except Exception:
        return []
    pages = data.get("query", {}).get("pages", {})
    sents: List[str] = []
    for page in pages.values():
        extract = page.get("extract", "")
        if extract:
            sents.extend(_clean_wiki_extract(extract, lang=lang))
    return sents


def fetch_wiki_sentences(lang: str, batches: int = 15, workers: int = 4) -> List[str]:
    seen: Set[str] = set()
    sentences: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_fetch_wiki_batch, lang) for _ in range(batches)]
        for fut in concurrent.futures.as_completed(futs):
            for s in fut.result():
                if s not in seen:
                    seen.add(s)
                    sentences.append(s)
    return sentences


def clean_existing_corpus(corpus_dir: Path) -> dict:
    """Filter profanity and slurs out of existing corpus files and refresh manifest counts."""
    counts: Dict[str, int] = {}
    for fname, lang, is_sent in (
        ("ru_words.txt", "ru", False),
        ("en_words.txt", "en", False),
        ("ru_sentences.txt", "ru", True),
        ("en_sentences.txt", "en", True),
    ):
        fpath = corpus_dir / fname
        if not fpath.exists():
            continue
        raw_lines = [ln.strip() for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if is_sent:
            kept = [ln for ln in raw_lines if _is_clean_sentence(ln, lang)]
        else:
            kept = [ln for ln in raw_lines if _is_clean_word(ln, lang)]
        fpath.write_text("\n".join(kept), encoding="utf-8")
        counts[fpath.stem] = len(kept)

    manifest_path = corpus_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update(counts)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean RU/EN words and Wikipedia sentences corpus.")
    parser.add_argument("--out-dir", type=Path, default=Path("assets/corpus"))
    parser.add_argument("--ru-words", type=int, default=25000)
    parser.add_argument("--en-words", type=int, default=20000)
    parser.add_argument("--wiki-batches", type=int, default=25)
    parser.add_argument("--clean-existing", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.clean_existing:
        manifest = clean_existing_corpus(args.out_dir)
        print("Corpus cleaned:", manifest)
        return

    ru_words = fetch_ru_words(args.ru_words)
    en_words = fetch_en_words(args.en_words)
    ru_sents = fetch_wiki_sentences("ru", batches=args.wiki_batches)
    en_sents = fetch_wiki_sentences("en", batches=max(12, args.wiki_batches // 2))

    (args.out_dir / "ru_words.txt").write_text("\n".join(ru_words), encoding="utf-8")
    (args.out_dir / "en_words.txt").write_text("\n".join(en_words), encoding="utf-8")
    (args.out_dir / "ru_sentences.txt").write_text("\n".join(ru_sents), encoding="utf-8")
    (args.out_dir / "en_sentences.txt").write_text("\n".join(en_sents), encoding="utf-8")

    manifest = {
        "ru_words": len(ru_words),
        "en_words": len(en_words),
        "ru_sentences": len(ru_sents),
        "en_sentences": len(en_sents),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Corpus built:", manifest)


if __name__ == "__main__":
    main()
