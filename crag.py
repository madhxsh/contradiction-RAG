#!/usr/bin/env python3
"""
crag.py - Contradiction-aware RAG (Retrieval Augmented Generation).

Pipeline
    1. RETRIEVE      top-k passages for the question (TF-IDF, or dense embeddings).
    2. EXPAND        for every hit, pull its nearest neighbours from the corpus so that
                     passages that *disagree* with a hit are surfaced even when they
                     don't match the question as well (counter-evidence retrieval).
    3. DETECT        compare every pair of passages from different documents:
                       - numeric conflicts   ("30 days" vs "14 days", same subject)
                       - negation conflicts  ("is certified" vs "is not certified")
                       - antonym conflicts   ("allowed" vs "prohibited")
                       - optional NLI model  (cross-encoder, if `transformers` is installed)
    4. RESOLVE       group conflicting passages into disputes; rank members by
                     credibility = 0.6 * source reliability + 0.4 * recency.
                     A dispute is "resolved" only if the winner leads by a clear margin.
    5. ANSWER        extractive answer that always shows the disagreement; optionally
                     an LLM answer (Ollama) that is told about the disputes.

Dependencies: numpy, scikit-learn (required); requests (only for Ollama);
              sentence-transformers / transformers (optional).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from gemma_backend import GEMMA_MODEL_ID, gemma_chat
from qwen_backend import QWEN_MODEL_ID, qwen_chat

# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #


@dataclass(eq=False)
class Passage:
    pid: int
    doc_id: str
    title: str
    source: str          # e.g. "official docs", "forum"
    date: date | None
    reliability: float   # 0..1, how much you trust this source
    text: str
    page: int | None = None


@dataclass
class Conflict:
    a: Passage
    b: Passage
    kind: str            # numeric | negation | antonym | nli
    confidence: float
    reason: str


@dataclass
class Dispute:
    members: list[Passage]
    credibility: dict[int, float]
    top: Passage
    dissent: list[tuple[Passage, Conflict]]
    corroboration: list[Passage]
    margin: float
    resolved: bool
    relevance: float


@dataclass
class Result:
    question: str
    hits: list[tuple[Passage, float]]
    conflicts: list[Conflict]
    disputes: list[Dispute]
    uncontested: list[Passage]
    confidence: str      # high | medium | low | none
    llm_answer: str | None = None


# --------------------------------------------------------------------------- #
# Text utilities
# --------------------------------------------------------------------------- #

STOP = set(
    """a an the of to in on at for by with from as is are was were be been being it its this that
    these those and or but if then than so such per within about into over under also can could may
    might will would should shall do does did has have had their there they them he she we you your
    our i my me us who whom which what when where why how all any each both some very just only
    their theirs his her hers one""".split()
)
NEG = {"not", "no", "never", "without", "none", "neither", "nor"}
CURRENCY = {"$", "€", "₹", "£", "rs", "inr"}
UNITS = {
    "%", "percent", "gb", "mb", "tb", "kb", "day", "week", "month", "year", "hour", "minute",
    "second", "million", "billion", "thousand", "kg", "km", "mg", "ms", "user", "seat", "request",
}
TOKEN_RE = re.compile(r"[$€₹£%]|\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    text = _strip_commas(text.lower())     # 1,000 -> 1000
    text = text.replace("cannot", "can not").replace("n't", " not")
    return TOKEN_RE.findall(text)


def stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def root(w: str) -> str:
    """Aggressive stemmer, only used to match antonym lexicon entries."""
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


def is_content(w: str) -> bool:
    return bool(WORD_RE.fullmatch(w)) and w not in STOP and w not in NEG and len(w) > 1


def analyze(text: str) -> list[str]:
    """Analyzer for TF-IDF: stemmed content words + numbers."""
    return [stem(t) for t in tokenize(text) if is_content(t) or NUM_RE.fullmatch(t)]


_GROUP_US = re.compile(r"(?<![\d,])\d{1,3}(?:,\d{3})+(?![\d,])")           # 1,200,000
_GROUP_IN = re.compile(r"(?<![\d,])\d{1,2}(?:,\d{2})+,\d{3}(?![\d,])")     # 12,00,000 (Indian)


def _strip_commas(text: str) -> str:
    for rx in (_GROUP_US, _GROUP_IN):
        text = rx.sub(lambda m: m.group(0).replace(",", ""), text)
    return text


_BULLET = re.compile(r"^\s*(?:[-*•▪●◦–]\s|\(?\d{1,3}[.)]\s|\([a-z]\)\s)")
_ABBR = re.compile(r"\b(e\.g|i\.e|Rs|No|Dr|Mr|Mrs|Ms|Prof|St|Sr|Jr|vs|etc|approx|Fig|Dept)\.")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def reflow(text: str) -> str:
    """Undo hard line wraps (PDFs, wrapped .txt) but keep headings, list items and short
    table rows on their own lines. Returns segments separated by newlines."""
    text = text.replace("­", "")
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)         # exam-\nination -> examination
    segs, cur = [], ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if cur:
                segs.append(cur)
                cur = ""
            continue
        if (cur and not cur.endswith((".", ":", ";", "!", "?")) and not _BULLET.match(line)
                and (line[0].islower() or len(cur) >= 50)):
            cur += " " + line
        else:
            if cur:
                segs.append(cur)
            cur = line
    if cur:
        segs.append(cur)
    return "\n".join(segs)


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for seg in reflow(text).split("\n"):
        seg = re.sub(r"^(\d{1,3})\.", lambda m: m.group(1) + "\x00", seg)   # "1. Bring ID" list marker
        seg = _ABBR.sub(lambda m: m.group(1) + "\x00", seg)    # "Rs. 500", "Dr. Rao" are not sentence ends
        for p in _SENT_SPLIT.split(seg):
            p = _BULLET.sub("", p.replace("\x00", ".")).strip()   # drop "1." / "-" list markers
            if p:
                out.append(p)
    return out


def course_fee_requires_explicit_match(question: str, hits: list[tuple[Passage, float]]) -> str | None:
    """Prevent general degree fees from being attributed to a named specialisation."""
    q = re.sub(r"\s+", " ", question.lower()).strip()
    if not re.search(r"\b(fee|fees|cost|tuition)\b", q):
        return None
    if not re.search(
        r"\b(cse|computer science|computer engineering)\b"
        r"|b\.?\s*e\s*(?:in\s*)?(?:cse|computer)",
        q,
    ):
        return None

    explicit = any(
        re.search(
            r"\b(cse|computer science|computer engineering)\b"
            r"|b\.?\s*e\s*(?:in\s*)?(?:cse|computer)",
            p.text.lower(),
        )
        for p, _ in hits
    )
    if explicit:
        return None
    return (
        "No passage explicitly names B.E. CSE or Computer Science. The corpus provides "
        "B.Tech fee schedules, but it does not establish that B.E. CSE has the same fee."
    )


COURSE_ALIASES = {
    "bca": r"\bbca\b",
    "mba": r"\bmba(?:-pt)?\b",
    "mca": r"\bmca\b",
    "bba": r"\bbba\b",
    "btech": r"\bb\.?\s*tech(?:\s*-\s*le|\s*/\s*m\.?\s*tech)?\b",
    "mtech": r"\bm\.?\s*tech(?:\s*\(pt\))?\b",
    "mcom": r"\bm\.?\s*com\b",
    "msc": r"\bm\.?\s*sc\b",
    "ma english": r"\bma[- ]english\b",
    "barch": r"\bb\.?\s*arch\b",
    "march": r"\bm\.?\s*arch\b",
}

FEE_CLAUSE_RE = re.compile(
    r"Rs\.?\s*[\d][\d,]*"
    r"(?:\s*(?:to|-|–)\s*Rs\.?\s*[\d][\d,]*)?"
    r"(?:\s+per\s+(?:semester|year)"
    r"|(?:\s*/\s*(?:semester|year))"
    r"|(?:\s+for\s+(?:first\s+)?(?:semester|year)))?",
    re.I,
)


def courses_without_fee_answer(question: str, hits: list[tuple[Passage, float]]) -> str | None:
    """Extract explicitly listed courses where no fee is shown."""
    q = re.sub(r"\s+", " ", question.lower()).strip()
    if not re.search(r"\b(no|without|without any|missing)\b", q) or not re.search(
        r"\b(fee|fees|cost)\b", q
    ):
        return None

    found: list[tuple[str, str, int | None]] = []
    marker = re.compile(
        r"Courses?\s+with\s+no\s+fee(?:s)?\s+shown\s+in\s+the\s+image\s*[:\-]?\s*(.+)",
        re.I,
    )
    for p, _ in hits:
        match = marker.search(p.text)
        if not match:
            continue
        text = match.group(1)
        items = [item.strip(" .;") for item in re.split(r",|\band\b", text) if item.strip(" .;")]
        for item in items:
            item = re.sub(r"\s+", " ", item).strip()
            if item:
                key = (item, p.doc_id, p.page)
                if key not in found:
                    found.append(key)

    if not found:
        return None

    lines = ["Courses explicitly listed as having no fee shown:"]
    for item, doc_id, page in found:
        cite_text = f"{doc_id}, p.{page}" if page else doc_id
        lines.append(f"- {item} ({cite_text})")
    return "\n".join(lines)


def course_fee_answer(question: str, hits: list[tuple[Passage, float]]) -> str | None:
    """Build a direct, cited answer for a named course without using the LLM."""
    q = re.sub(r"\s+", " ", question.lower()).strip()
    matched_alias = None
    alias_rx = None
    for name, rx_text in COURSE_ALIASES.items():
        if re.search(rx_text, q):
            matched_alias = name
            alias_rx = re.compile(rx_text, re.I)
            break
    if alias_rx is None:
        return None

    found: list[tuple[str, str, int | None]] = []
    seen: set[tuple[str, str, int | None]] = set()
    for p, _ in hits:
        for match in alias_rx.finditer(p.text):
            before = p.text[max(0, match.start() - 24):match.start()].lower()
            after_label = p.text[match.start():match.start() + 24].lower()
            if matched_alias == "mtech":
                if re.search(r"(?:b\.?\s*tech\s*/\s*|/)\s*$", before):
                    continue
                if re.search(r"^\s*(?:\(\s*pt\s*\))", after_label):
                    continue
            after = p.text[match.start():match.start() + 180]
            fee = FEE_CLAUSE_RE.search(after)
            if not fee:
                continue
            clause = re.sub(r"\s+", " ", fee.group(0).strip())
            key = (clause, p.doc_id, p.page)
            if key not in seen:
                seen.add(key)
                found.append(key)

    if not found:
        return None

    lines = [f"{matched_alias.upper()} fee from the supplied passages:"]
    for clause, doc_id, page in found:
        cite_text = f"{doc_id}, p.{page}" if page else doc_id
        lines.append(f"- {clause} ({cite_text})")
    if len(found) > 1:
        normalized_clauses = {
            re.sub(r"[^0-9]", "", clause)
            for clause, _, _ in found
        }
        if len(normalized_clauses) == 1:
            lines.append("Multiple passages report the same fee.")
        else:
            lines.append("The passages provide different figures; the RAG does not need to choose a source unless the evidence gives a documented resolution.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Corpus loading
# --------------------------------------------------------------------------- #


SUPPORTED = {".pdf", ".json", ".txt", ".md"}
META_FIELDS = {"title", "source", "date", "reliability"}

_MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august",
                "september", "october", "november", "december"]
_DATE_PATS = [
    (re.compile(r"(?<!\d)(\d{4})[-_./](\d{1,2})[-_./](\d{1,2})(?!\d)"), "ymd"),
    (re.compile(r"(?<!\d)(\d{1,2})[-_./](\d{1,2})[-_./](\d{4})(?!\d)"), "dmy"),
    (re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?[\s-]+([A-Za-z]{3,9})\.?,?[\s-]+(\d{4})(?!\d)"), "dMy"),
    (re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})(?!\d)"), "Mdy"),
]
_PAGE_NO = re.compile(r"^\s*(?:page\s*)?\d{1,3}(?:\s*(?:of|/)\s*\d{1,3})?\s*$", re.I)
_DATE_LABEL = re.compile(
    r"(?im)^\s*(?:(?:date|issue date|issued on)\s*[:\-]|dated\s*[:\-]?)\s*(.{0,30})")


def _month(word: str) -> int | None:
    w = word.lower().rstrip(".")
    for i, name in enumerate(_MONTH_NAMES, 1):
        if w == name or w == name[:3] or (i == 9 and w == "sept"):
            return i
    return None


def _mk_date(kind: str, g) -> date | None:
    try:
        if kind == "ymd":
            return date(int(g[0]), int(g[1]), int(g[2]))
        if kind == "dmy":                          # day-first (DD-MM-YYYY), as used in India
            d, m, y = int(g[0]), int(g[1]), int(g[2])
            if m > 12 >= d:
                d, m = m, d
            return date(y, m, d)
        month = _month(g[1] if kind == "dMy" else g[0])
        if month is None:
            return None
        return date(int(g[2]), month, int(g[0] if kind == "dMy" else g[1]))
    except ValueError:
        return None


def _find_date(s: str) -> date | None:
    best = None
    for rx, kind in _DATE_PATS:
        for m in rx.finditer(s):
            d = _mk_date(kind, m.groups())
            if d and 1990 <= d.year <= 2100 and (best is None or m.start() < best[0]):
                best = (m.start(), d)
    return best[1] if best else None


def _to_date(v) -> date | None:
    if not v:
        return None
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v))
    except ValueError:
        d = _find_date(str(v))
        if d is None:
            raise ValueError(f"Cannot read date '{v}'. Use YYYY-MM-DD.") from None
        return d


def _read_pdf(path: Path) -> list[dict]:
    """One doc per page (same id, so conflicts are only looked for *between* files)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError("Reading PDFs needs the pypdf package: pip install pypdf") from None
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("it is password-protected")
        pages = [(pg.extract_text() or "") for pg in reader.pages]
        try:
            created = reader.metadata.creation_date.date() if reader.metadata else None
        except Exception:
            created = None
    except ValueError as e:
        raise ValueError(f"{path.name}: {e}") from None
    except Exception as e:
        raise ValueError(f"Could not read {path.name}: {e}") from None

    # Drop page numbers and repeated headers/footers, but retain repeated labels in
    # the body (for example, course names repeated across fee tables).
    pages = ["\n".join(ln for ln in t.splitlines() if not _PAGE_NO.match(ln)) for t in pages]
    if len(pages) >= 3:
        occurrences = defaultdict(list)
        for page_index, text in enumerate(pages):
            lines = [line for line in text.splitlines() if line.strip()]
            for position, line in enumerate(lines):
                occurrences[line.strip().lower()].append(
                    (page_index, position, len(lines))
                )
        limit = max(3, 0.6 * len(pages))
        repeated_boundary_lines = {
            line for line, positions in occurrences.items()
            if len({page for page, _, _ in positions}) >= limit
            and all(position < 2 or position >= line_count - 2
                    for _, position, line_count in positions)
        }
        pages = [
            "\n".join(
                line for line in text.splitlines()
                if line.strip().lower() not in repeated_boundary_lines
            )
            for text in pages
        ]
    if sum(len(t.strip()) for t in pages) < 20:
        raise ValueError(f"{path.name} has no selectable text (a scanned PDF?). "
                         "Run OCR on it first, e.g. with ocrmypdf, then try again.")

    first = next((t for t in pages if t.strip()), "")
    d = _find_date(path.stem)                       # 1) date in the file name
    if d is None:                                   # 2) a "Date: ..." line on the first page
        m = _DATE_LABEL.search(first[:1000])
        d = _find_date(m.group(1)) if m else None
    d = d or created                                # 3) PDF creation date
    return [{"id": path.stem, "title": path.stem, "text": t, "page": i,
             "date": d.isoformat() if d else None, "_file": path.name}
            for i, t in enumerate(pages, 1) if t.strip()]


def _read_docs(p: Path) -> list[dict]:
    ext = p.suffix.lower()
    if ext == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else [data]
    if ext == ".pdf":
        return _read_pdf(p)
    d = _find_date(p.stem)
    return [{"id": p.stem, "text": p.read_text(encoding="utf-8", errors="replace"),
             "date": d.isoformat() if d else None, "_file": p.name}]


def _expand(paths, explicit: bool = True) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += _expand(sorted(p.iterdir()), explicit=False)
        elif p.suffix.lower() in SUPPORTED:
            out.append(p)
        elif explicit:
            raise ValueError(f"Unsupported file type: {p.name} (use .pdf, .json, .txt or .md)")
    return out


def load_corpus(path, chunk_sentences: int = 1) -> list[Passage]:
    """Load docs from PDF / JSON / TXT / MD files, folders of them, or a list of paths.

    JSON doc fields: id, text (required); title, source, date (YYYY-MM-DD),
    reliability (0..1) optional. For PDF/TXT/MD files the date is read from the file
    name or a "Date:" line, and source/date/reliability can be set in a `meta.json`
    (next to the files, or uploaded with them):
        {"circular_old.pdf": {"source": "notice board", "reliability": 0.4}}
    """
    files = _expand(path if isinstance(path, (list, tuple)) else [path])
    meta: dict = {}
    for f in files:
        if f.name.lower() == "meta.json":
            meta.update(json.loads(f.read_text(encoding="utf-8")))
    docs = []
    for f in files:
        if f.name.lower() == "meta.json":
            continue
        for d in _read_docs(f):
            extra = meta.get(f.name) if d.get("_file") else None
            if extra:
                d.update({k: v for k, v in extra.items() if k in META_FIELDS})
            docs.append(d)

    passages: list[Passage] = []
    for d in docs:
        d_date = _to_date(d.get("date"))
        sents = split_sentences(d["text"])
        paired = []
        index = 0
        while index < len(sents):
            label = sents[index].strip()
            if (
                index + 1 < len(sents)
                and re.fullmatch(r"[A-Z][A-Z0-9 .&()/+-]{0,30}", label)
                and re.match(
                    r"(?i)^(?:fees?\s+ranges?\s+from\s+)?(?:Rs\.?\s*|₹\s*)[\d,]+",
                    sents[index + 1].strip(),
                )
            ):
                paired.append(f"{label}: {sents[index + 1].strip()}")
                index += 2
            else:
                paired.append(sents[index])
                index += 1
        for i in range(0, len(paired), chunk_sentences):
            passages.append(
                Passage(
                    pid=len(passages),
                    doc_id=d["id"],
                    title=d.get("title", d["id"]),
                    source=d.get("source", "unknown"),
                    date=d_date,
                    reliability=float(d.get("reliability", 0.5)),
                    text=" ".join(paired[i : i + chunk_sentences]),
                    page=d.get("page"),
                )
            )
    if not passages:
        raise ValueError("No text found in the corpus.")
    return passages


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


class Retriever:
    def __init__(self, passages: list[Passage], embed_model: str | None = None):
        self.passages = passages
        self.dense = embed_model is not None
        texts = [p.text for p in passages]
        if self.dense:
            from sentence_transformers import SentenceTransformer  # optional

            self.model = SentenceTransformer(embed_model)
            self.M = np.asarray(self.model.encode(texts, normalize_embeddings=True))
        else:
            self.vec = TfidfVectorizer(analyzer=analyze, sublinear_tf=True)
            self.M = self.vec.fit_transform(texts)

    def query_sims(self, query: str) -> np.ndarray:
        if self.dense:
            q = self.model.encode([query], normalize_embeddings=True)[0]
            return self.M @ q
        return (self.M @ self.vec.transform([query]).T).toarray().ravel()

    def passage_sims(self, p: Passage) -> np.ndarray:
        if self.dense:
            return self.M @ self.M[p.pid]
        return (self.M @ self.M[p.pid].T).toarray().ravel()

    def neighbors(self, p: Passage, m: int, min_sim: float) -> list[tuple[Passage, float]]:
        sims = self.passage_sims(p)
        out = []
        for i in np.argsort(-sims):
            if i == p.pid:
                continue
            if sims[i] < min_sim or len(out) >= m:
                break
            out.append((self.passages[i], float(sims[i])))
        return out


class RetrievalBackend(Protocol):
    dense: bool

    def query_sims(self, query: str) -> np.ndarray: ...

    def neighbors(
        self, passage: Passage, m: int, min_sim: float
    ) -> list[tuple[Passage, float]]: ...


# --------------------------------------------------------------------------- #
# Contradiction detection
# --------------------------------------------------------------------------- #

_ANT_RAW = [
    ("increase", "decrease"), ("increase", "reduce"), ("allow", "prohibit"), ("allow", "forbid"),
    ("permit", "prohibit"), ("enable", "disable"), ("safe", "unsafe"), ("effective", "ineffective"),
    ("approve", "reject"), ("accept", "reject"), ("true", "false"), ("open", "close"),
    ("before", "after"), ("higher", "lower"), ("faster", "slower"), ("larger", "smaller"),
    ("support", "unsupport"), ("required", "optional"), ("mandatory", "optional"),
    ("public", "private"), ("legal", "illegal"), ("include", "exclude"),
    ("available", "unavailable"), ("certified", "uncertified"), ("win", "lose"),
    ("pass", "fail"), ("rise", "fall"), ("gain", "lose"), ("start", "stop"),
    ("positive", "negative"), ("confirm", "deny"), ("legal", "banned"), ("free", "paid"),
]
ANT_PAIRS = [(root(x), root(y)) for x, y in _ANT_RAW]


def _numbers(tokens: list[str]):
    out = []
    for i, t in enumerate(tokens):
        if not NUM_RE.fullmatch(t):
            continue
        unit = ""
        if i > 0 and tokens[i - 1] in CURRENCY:
            unit = tokens[i - 1]
        elif i + 1 < len(tokens) and (tokens[i + 1] == "%" or stem(tokens[i + 1]) in UNITS):
            unit = stem(tokens[i + 1])
        ctx = {stem(w) for w in tokens[max(0, i - 5) : i + 6] if is_content(w)} - {unit}
        out.append((float(t), unit, ctx))
    return out


def numeric_conflict(a: list[str], b: list[str]):
    best = None
    for va, ua, ca in _numbers(a):
        for vb, ub, cb in _numbers(b):
            if ua != ub or math.isclose(va, vb, rel_tol=1e-6):
                continue
            shared = ca & cb
            if not shared:
                continue
            frac = len(shared) / min(len(ca), len(cb))
            if len(shared) >= 2 or frac >= 0.5:
                conf = round(min(0.95, 0.55 + 0.4 * frac), 2)
                if ua in CURRENCY:
                    fmt = (lambda v: f"{ua}{v:g}") if len(ua) == 1 else (lambda v: f"{ {'rs': 'Rs', 'inr': 'INR'}[ua] } {v:g}")
                else:
                    fmt = lambda v: f"{v:g} {ua}".strip()  # noqa: E731
                reason = f"{fmt(va)} vs {fmt(vb)} (shared context: {', '.join(sorted(shared))})"
                if best is None or conf > best[1]:
                    best = ("numeric", conf, reason)
    return best


def negation_conflict(a: list[str], b: list[str]):
    if sum(t in NEG for t in a) % 2 == sum(t in NEG for t in b) % 2:
        return None
    keep = lambda toks: {stem(t) for t in toks if is_content(t) or NUM_RE.fullmatch(t)}  # noqa: E731
    ca, cb = keep(a), keep(b)
    if min(len(ca), len(cb)) < 3:
        return None
    overlap = len(ca & cb) / min(len(ca), len(cb))
    if overlap >= 0.6:
        return ("negation", round(min(0.95, 0.5 + 0.4 * overlap), 2),
                "one passage negates a statement the other asserts")
    return None


def antonym_conflict(a: list[str], b: list[str]):
    ma, mb = {}, {}
    for t in a:
        if is_content(t):
            ma.setdefault(root(t), t)
    for t in b:
        if is_content(t):
            mb.setdefault(root(t), t)
    for x, y in ANT_PAIRS:
        for u, v in ((x, y), (y, x)):
            if u in ma and v in mb:
                rest_a, rest_b = set(ma) - {u, v}, set(mb) - {u, v}
                if min(len(rest_a), len(rest_b)) < 2:
                    continue
                overlap = len(rest_a & rest_b) / min(len(rest_a), len(rest_b))
                if overlap >= 0.5:
                    return ("antonym", round(min(0.9, 0.5 + 0.4 * overlap), 2),
                            f"'{ma[u]}' vs '{mb[v]}' about the same subject")
    return None


class NLIModel:
    """Optional neural contradiction scorer (needs `transformers` + a model download)."""

    def __init__(self, model: str = "cross-encoder/nli-deberta-v3-small"):
        from transformers import pipeline  # optional

        self.pipe = pipeline("text-classification", model=model, top_k=None)

    def _p(self, a: str, b: str) -> float:
        out = self.pipe([{"text": a, "text_pair": b}])[0]
        return next((d["score"] for d in out if d["label"].lower().startswith("contra")), 0.0)

    def contradiction_prob(self, a: str, b: str) -> float:
        return (self._p(a, b) + self._p(b, a)) / 2


class LLMJudge:
    """Asks a local LLM (through Ollama) whether two passages contradict each other.

    Only pairs that share enough vocabulary are sent (a contradiction needs a common
    subject), and at most `budget` model calls are made per question, so a slow CPU
    model stays usable. Verdicts are cached.
    """

    PROMPT = (
        "You are checking two statements from different sources for a factual conflict.\n\n"
        "A: {a}\nB: {b}\n\n"
        "Do A and B contradict each other, i.e. do they make claims about the SAME thing "
        "that cannot both be true? Statements about different things, or where one only adds "
        "detail, do NOT contradict.\n\n"
        'Reply with JSON only: {{"contradiction": true or false, "confidence": a number '
        'between 0 and 1, "reason": "one short sentence"}}'
    )

    def __init__(self, chat, min_overlap: float = 0.3, budget: int = 30):
        self.chat, self.min_overlap, self.budget = chat, min_overlap, budget
        self.calls = 0
        self.cache: dict[tuple[int, int], tuple[bool, float, str]] = {}

    def begin_query(self) -> None:
        self.calls = 0

    @staticmethod
    def _overlap(ta: list[str], tb: list[str]) -> float:
        ca = {stem(t) for t in ta if is_content(t)}
        cb = {stem(t) for t in tb if is_content(t)}
        return len(ca & cb) / min(len(ca), len(cb)) if ca and cb else 0.0

    @staticmethod
    def _parse(raw: str):
        obj = None
        try:
            obj = json.loads(raw)
        except ValueError:
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                except ValueError:
                    obj = None
        if not isinstance(obj, dict) or "contradiction" not in obj:
            return None
        v = obj["contradiction"]
        yes = v if isinstance(v, bool) else str(v).strip().lower() in {"true", "yes"}
        try:
            conf = min(1.0, max(0.0, float(obj.get("confidence", 0.7))))
        except (TypeError, ValueError):
            conf = 0.7
        return yes, round(conf, 2), str(obj.get("reason", "")).strip() or "judged by LLM"

    def judge(self, a: Passage, b: Passage, ta: list[str], tb: list[str]):
        """Return (is_contradiction, confidence, reason), or None if the pair was skipped."""
        key = (min(a.pid, b.pid), max(a.pid, b.pid))
        if key in self.cache:
            return self.cache[key]
        if self._overlap(ta, tb) < self.min_overlap or self.calls >= self.budget:
            return None
        self.calls += 1
        verdict = self._parse(self.chat([{"role": "user",
                                          "content": self.PROMPT.format(a=a.text, b=b.text)}]))
        if verdict is not None:      # unparseable answers are not cached, rules decide instead
            self.cache[key] = verdict
        return verdict


class ContradictionDetector:
    """Rules (+ optional NLI model). If an LLM judge is set, it has the final say on every
    pair it examined; pairs it skipped (low overlap / over budget) fall back to the rules."""

    def __init__(self, nli: NLIModel | None = None, threshold: float = 0.5,
                 nli_threshold: float = 0.8, judge: LLMJudge | None = None):
        self.nli, self.threshold, self.nli_threshold = nli, threshold, nli_threshold
        self.judge = judge

    def begin_query(self) -> None:
        if self.judge is not None:
            self.judge.begin_query()

    def check(self, a: Passage, b: Passage) -> Conflict | None:
        ta, tb = tokenize(a.text), tokenize(b.text)
        found = [r for r in (numeric_conflict(ta, tb), negation_conflict(ta, tb),
                             antonym_conflict(ta, tb)) if r]
        if self.nli is not None:
            p = self.nli.contradiction_prob(a.text, b.text)
            if p >= self.nli_threshold:
                found.append(("nli", round(p, 2), f"NLI contradiction probability {p:.2f}"))
        rule = max(found, key=lambda r: r[1]) if found else None

        if self.judge is not None:
            v = self.judge.judge(a, b, ta, tb)
            if v is not None:
                ok, conf, why = v
                if not ok or conf < self.threshold:
                    return None
                reason = f"{why} (rule hint: {rule[2]})" if rule else why
                return Conflict(a, b, "llm", conf, reason)

        if rule is None:
            return None
        kind, conf, reason = rule
        return Conflict(a, b, kind, conf, reason) if conf >= self.threshold else None


# --------------------------------------------------------------------------- #
# The RAG pipeline
# --------------------------------------------------------------------------- #

RECENCY_TAU_DAYS = 365.0


def cite(p: Passage) -> str:
    where = f"{p.doc_id}, p.{p.page}" if p.page else p.doc_id
    return f"{where} ({p.source}, {p.date or 'undated'}, reliability {p.reliability:.2f})"


class ContradictionRAG:
    def __init__(
        self,
        passages: list[Passage],
        k: int = 8,
        expand: int = 3,
        min_sim: float | None = None,
        min_score: float | None = None,
        margin: float = 0.15,
        rel_ratio: float = 0.5,
        retriever: RetrievalBackend | None = None,
        detector: ContradictionDetector | None = None,
        generator=None,                      # callable(prompt) -> str
    ):
        self.passages = passages
        self.retriever = retriever or Retriever(passages)
        dense = self.retriever.dense
        self.k, self.expand = k, expand
        self.min_sim = min_sim if min_sim is not None else (0.5 if dense else 0.25)
        self.min_score = min_score if min_score is not None else (0.25 if dense else 0.05)
        self.margin, self.rel_ratio = margin, rel_ratio
        self.detector = detector or ContradictionDetector()
        self.generator = generator

    # -- main entry point ---------------------------------------------------
    def ask(self, question: str) -> Result:
        self.detector.begin_query()
        qs = self.retriever.query_sims(question)
        order = [int(i) for i in np.argsort(-qs)[: self.k] if qs[i] >= self.min_score]
        if not order:
            return Result(question, [], [], [], [], "none")
        hits = [(self.passages[i], float(qs[i])) for i in order]
        relevance = {p.pid: float(qs[p.pid]) for p in self.passages}

        pool = {p.pid: p for p, _ in hits}
        for p, _ in hits:
            for q, _s in self.retriever.neighbors(p, self.expand, self.min_sim):
                pool.setdefault(q.pid, q)

        conflicts = []
        for a, b in combinations(pool.values(), 2):
            if a.doc_id == b.doc_id:
                continue
            c = self.detector.check(a, b)
            if c:
                conflicts.append(c)

        best = hits[0][1]
        disputes = [d for d in self._disputes(conflicts, relevance) if d.relevance >= self.rel_ratio * best]
        disputes.sort(key=lambda d: -d.relevance)

        in_dispute = {m.pid for d in disputes for m in d.members}
        uncontested = [p for p, s in hits if p.pid not in in_dispute and s >= self.rel_ratio * best
                       and len(p.text.split()) >= 4][:2]       # skip headings / fragments

        if not disputes:
            conf = "high"
        elif all(d.resolved for d in disputes):
            conf = "medium"
        else:
            conf = "low"

        res = Result(question, hits, conflicts, disputes, uncontested, conf)
        if self.generator is not None:
            try:
                missing_course_fee = course_fee_requires_explicit_match(question, hits)
                named_course_fee = course_fee_answer(question, hits)
                no_fee_answer = courses_without_fee_answer(question, hits)
                res.llm_answer = (
                    missing_course_fee
                    if missing_course_fee
                    else no_fee_answer
                    if no_fee_answer
                    else named_course_fee
                    if named_course_fee
                    else self.generator(self.build_prompt(res))
                )
            except RuntimeError as e:        # keep the extractive answer if the LLM is down
                res.llm_answer = f"(LLM answer unavailable: {e})"
        return res

    # -- disputes -----------------------------------------------------------
    def _disputes(self, conflicts: list[Conflict], relevance: dict[int, float]) -> list[Dispute]:
        parent: dict[int, int] = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        byid: dict[int, Passage] = {}
        adj: dict[int, list[tuple[Passage, Conflict]]] = defaultdict(list)
        for c in conflicts:
            byid[c.a.pid], byid[c.b.pid] = c.a, c.b
            parent[find(c.a.pid)] = find(c.b.pid)
            adj[c.a.pid].append((c.b, c))
            adj[c.b.pid].append((c.a, c))

        comps: dict[int, list[int]] = defaultdict(list)
        for pid in byid:
            comps[find(pid)].append(pid)

        out = []
        for pids in comps.values():
            members = [byid[i] for i in pids]
            dated = [m.date for m in members if m.date]
            newest = max(dated) if dated else None

            def cred(m: Passage) -> float:
                rec = math.exp(-(newest - m.date).days / RECENCY_TAU_DAYS) if newest and m.date else 0.5
                return 0.6 * m.reliability + 0.4 * rec

            scores = {m.pid: cred(m) for m in members}
            top = max(members, key=lambda m: scores[m.pid])
            dissent = adj[top.pid]
            dissent_ids = {o.pid for o, _ in dissent}
            corro = [m for m in members if m.pid != top.pid and m.pid not in dissent_ids
                     and m.doc_id != top.doc_id]
            margin = scores[top.pid] - max(scores[o.pid] for o, _ in dissent)
            out.append(Dispute(
                members=members, credibility=scores, top=top, dissent=dissent,
                corroboration=corro, margin=margin, resolved=margin >= self.margin,
                relevance=max(relevance[m.pid] for m in members),
            ))
        return out

    # -- answer rendering ---------------------------------------------------
    def build_prompt(self, res: Result) -> str:
        lines = ["Answer the question using ONLY the passages below.",
                 "Some passages contradict each other. Never silently pick one: state the disagreement,",
                 "say which source seems more credible (reliability, recency) and why, and say when",
                 "the conflict cannot be resolved.",
                 "For course-fee questions, match each fee to its course. If the passages show multiple",
                 "fee schedules, report each amount with its page or academic year instead of choosing",
                 "one or claiming the fee is absent.",
                 "Do NOT infer that B.E. CSE, CSE, or Computer Science is the same as B.Tech/B.E.",
                 "unless a passage explicitly says so. Do NOT invent a fee range or page citation.",
                 "If no passage explicitly names the course asked in the question, answer that the",
                 "corpus does not provide that course's fee and include only explicitly named B.Tech",
                 "fees as a separate, clearly labelled note.",
                 "Do not call unrelated passages or headings a disagreement. A passage about MCA or",
                 "an untitled fee table is not evidence of the BCA fee, even if it appears nearby.",
                 "Do not prefer a source merely because its range is wider or its passage is longer.",
                 "When sources have equal reliability and dates, say that neither is preferred.", "", "PASSAGES:"]
        for p, _ in res.hits:
            lines.append(f"- [{cite(p)}] {p.text}")
        if res.disputes:
            lines += ["", "DETECTED CONTRADICTIONS:"]
            for d in res.disputes:
                for other, c in d.dissent:
                    lines.append(f"- '{d.top.text}' [{d.top.doc_id}] vs '{other.text}' [{other.doc_id}]: {c.reason}")
        lines += ["", f"QUESTION: {res.question}", "ANSWER:"]
        return "\n".join(lines)

    @staticmethod
    def render(res: Result) -> str:
        out = [f"Q: {res.question}", ""]
        if res.confidence == "none":
            return "\n".join(out + ["No relevant passages found."])
        out.append("ANSWER")
        for d in res.disputes:
            if d.resolved:
                out.append(f"  {d.top.text}")
                out.append(f"    best supported by {cite(d.top)}")
                if d.corroboration:
                    out.append("    also stated by: " + "; ".join(cite(m) for m in d.corroboration))
                out.append(f"  [!] CONFLICT - {len(d.dissent)} source(s) disagree:")
            else:
                out.append("  [!] Sources disagree and cannot be reconciled reliably:")
                out.append(f"    - {d.top.text}   <- {cite(d.top)}")
            for other, c in d.dissent:
                out.append(f"    - {other.text}   <- {cite(other)}")
                out.append(f"      ({c.kind}, confidence {c.confidence:.2f}: {c.reason})")
            out.append("")
        for p in res.uncontested:
            out.append(f"  {p.text}")
            out.append(f"    from {cite(p)}")
        label = {"high": "high (no contradictions found)",
                 "medium": "medium (conflicts resolved by source reliability + recency)",
                 "low": "low (unresolved conflict between sources)"}[res.confidence]
        out += ["", f"Confidence: {label}"]
        if res.llm_answer:
            out += ["", "LLM ANSWER", res.llm_answer.strip()]
        return "\n".join(out)


# --------------------------------------------------------------------------- #
# Optional LLM generator (Ollama)
# --------------------------------------------------------------------------- #


def _ollama_host(host: str | None = None) -> str:
    host = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    if not host.startswith("http"):
        host = "http://" + host
    return host.rstrip("/")


# Ollama is local, so never send these requests through a system HTTP proxy.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _ollama_request(host, path: str, payload=None, timeout: float = 300):
    url = _ollama_host(host) + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama error {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        raise RuntimeError(f"Cannot reach Ollama at {_ollama_host(host)} ({e}). "
                           "Start the Ollama app or run `ollama serve`.") from None


def list_ollama_models(host=None) -> list[str]:
    data = _ollama_request(host, "/api/tags", timeout=10)
    return sorted(m["name"] for m in data.get("models", []))


def resolve_model(name: str, host=None) -> str:
    """Match 'llama3' to an installed tag such as 'llama3:latest' or 'llama3.1:8b'."""
    available = list_ollama_models(host)
    for m in available:
        if m == name:
            return m
    for m in available:
        if m.split(":")[0] == name or m.startswith(name):
            return m
    raise RuntimeError(f"Model '{name}' is not installed in Ollama. "
                       f"Installed: {', '.join(available) or 'none'}")


def ollama_chat(model: str, host=None, json_mode: bool = False, temperature: float = 0.0):
    def chat(messages: list[dict]) -> str:
        payload = {"model": model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature}}
        if json_mode:
            payload["format"] = "json"
        return _ollama_request(host, "/api/chat", payload)["message"]["content"]

    return chat


def ollama_generator(model: str, host=None):
    chat = ollama_chat(model, host)
    return lambda prompt: chat([{"role": "user", "content": prompt}])


def build_rag(passages: list[Passage], answer_model: str | None = None,
              judge_model: str | None = None, host: str | None = None, nli: bool = False,
              embed: str | None = None, judge_budget: int = 30,
              use_chroma: bool = False, **kw) -> ContradictionRAG:
    """Assemble the pipeline. The answer model writes the final response, while the
    optional judge model decides whether passages contradict. Set use_chroma to persist
    passage embeddings and retrieve through the local ChromaDB collection."""
    judge = None
    if judge_model:
        judge_chat = (
            gemma_chat(GEMMA_MODEL_ID, json_mode=True, max_new_tokens=192)
            if judge_model == GEMMA_MODEL_ID
            else qwen_chat(QWEN_MODEL_ID, json_mode=True, max_new_tokens=192)
            if judge_model == QWEN_MODEL_ID
            else ollama_chat(resolve_model(judge_model, host), host, json_mode=True)
        )
        judge = LLMJudge(judge_chat, budget=judge_budget)
    if answer_model == GEMMA_MODEL_ID:
        answer_chat = gemma_chat(GEMMA_MODEL_ID)
        generator = lambda prompt: answer_chat([{"role": "user", "content": prompt}])
    elif answer_model == QWEN_MODEL_ID:
        answer_chat = qwen_chat(QWEN_MODEL_ID)
        generator = lambda prompt: answer_chat([{"role": "user", "content": prompt}])
    else:
        generator = ollama_generator(resolve_model(answer_model, host), host) if answer_model else None
    if use_chroma:
        from memory.vector_db import ChromaRetriever

        retriever = ChromaRetriever(passages, model_name=embed or "all-MiniLM-L6-v2")
    else:
        retriever = Retriever(passages, embed)
    return ContradictionRAG(
        passages, retriever=retriever,
        detector=ContradictionDetector(NLIModel() if nli else None, judge=judge),
        generator=generator, **kw)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

DEMO_QUESTIONS = [
    "How much does Pro cost?",
    "What is the refund window?",
    "How long are deleted files kept?",
    "Is AcmeCloud SOC 2 certified?",
    "Is data encrypted?",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Contradiction-aware RAG")
    ap.add_argument("question", nargs="?", help="question to ask (omit for --interactive / --demo)")
    ap.add_argument("--corpus", nargs="+", default=[str(Path(__file__).with_name("sample_docs.json"))],
                    help="one or more PDF / JSON / TXT / MD files, or folders of them")
    ap.add_argument("-k", type=int, default=5, help="passages to retrieve")
    ap.add_argument("--expand", type=int, default=3, help="neighbours per hit for counter-evidence")
    ap.add_argument("--chunk", type=int, default=1, help="sentences per passage")
    ap.add_argument("--embed", metavar="MODEL", help="use sentence-transformers model, e.g. all-MiniLM-L6-v2")
    ap.add_argument("--chroma", action="store_true",
                    help="use persistent ChromaDB retrieval (uses memory/vector_store)")
    ap.add_argument("--nli", action="store_true", help="add a neural NLI contradiction scorer")
    ap.add_argument("--ollama", metavar="MODEL", help="also write an answer with this local Ollama model (e.g. llama3.1)")
    ap.add_argument("--judge", metavar="MODEL", help="use this local Ollama model to judge contradictions (e.g. qwen2.5)")
    ap.add_argument("--judge-budget", type=int, default=30, help="max judge calls per question")
    ap.add_argument("--host", help="Ollama address (default http://localhost:11434 or $OLLAMA_HOST)")
    ap.add_argument("--models", action="store_true", help="list installed Ollama models and exit")
    ap.add_argument("--demo", action="store_true", help="run the built-in demo questions")
    ap.add_argument("--interactive", "-i", action="store_true")
    ap.add_argument("--json", action="store_true", help="print machine-readable output")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.models:
        try:
            print("\n".join(list_ollama_models(args.host)) or "No models installed.")
        except RuntimeError as e:
            print(f"Error: {e}")
            return 1
        return 0

    try:
        passages = load_corpus(args.corpus, args.chunk)
    except (ValueError, RuntimeError, OSError, KeyError) as e:
        print(f"Error: {e}")
        return 1
    try:
        rag = build_rag(passages, answer_model=args.ollama, judge_model=args.judge,
                        host=args.host, nli=args.nli, embed=args.embed,
                        judge_budget=args.judge_budget, use_chroma=args.chroma,
                        k=args.k, expand=args.expand)
    except RuntimeError as e:
        print(f"Error: {e}")
        return 1

    def run(q: str):
        try:
            res = rag.ask(q)
        except RuntimeError as e:
            print(f"Error: {e}")
            return
        if args.json:
            print(json.dumps({
                "question": q, "confidence": res.confidence,
                "disputes": [{"preferred": d.top.text, "preferred_source": d.top.doc_id,
                              "resolved": d.resolved, "margin": round(d.margin, 3),
                              "dissent": [{"text": o.text, "source": o.doc_id, "kind": c.kind,
                                           "confidence": c.confidence, "reason": c.reason}
                                          for o, c in d.dissent]} for d in res.disputes],
                "uncontested": [p.text for p in res.uncontested],
                "llm_answer": res.llm_answer,
            }, indent=2))
        else:
            print(rag.render(res))
            print("\n" + "-" * 72 + "\n")

    if args.demo:
        for q in DEMO_QUESTIONS:
            run(q)
    elif args.interactive:
        while True:
            try:
                q = input("question> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q:
                run(q)
    elif args.question:
        run(args.question)
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
