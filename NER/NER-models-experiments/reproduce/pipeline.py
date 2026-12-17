"""Rebuild the frozen inputs, publish spans, and measure agreement with Astra."""

import csv
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path

from annotation_evaluator import _TRANSLATION, _counts, _maximum_matching, normalize_text
from source_rules import CATEGORIES, clean_span, eligible_phrase, integrity_span

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[1] / "training"
OCR_PREFIX = re.compile(r"\^{2,}(?=[A-Za-zА-Яа-яЁё0-9]*[A-Za-zА-Яа-яЁё])[A-Za-zА-Яа-яЁё0-9]+")


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_corpus():
    frozen = read_jsonl(HERE / "corpus.jsonl")
    csv.field_size_limit(10_000_000)
    with (TRAIN / "data_text_30.csv").open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream))
    if len(frozen) != 30 or len(source) != 30:
        raise ValueError("The frozen evaluation corpus must have exactly 30 articles")
    for index, (doc, row) in enumerate(zip(frozen, source, strict=True), 1):
        article = f"article_{index:03d}"
        value = row["Scientific text"]
        if (doc["article_id"] != article or doc["link"] != row["Link"]
                or hashlib.sha256(value.encode("utf-8")).hexdigest() != doc["text_sha256"]):
            raise ValueError(f"{article}: CSV does not match the final v2 input")
        previous = 0
        for start, end in doc["segments"] + doc["continuation"]:
            if not previous <= start < end <= len(value):
                raise ValueError(f"{article}: invalid scientific segment")
            previous = end
        if any(not 0 <= start < end <= len(value) for start, end in doc["excluded"]):
            raise ValueError(f"{article}: invalid exclusion")
        doc["text"] = value
    if sum(len(d["segments"]) + len(d["continuation"]) for d in frozen) != 292:
        raise ValueError("The frozen evaluation corpus must have exactly 292 segments")
    return frozen


def record(text, category, start, end, score):
    quote = text[start:end]
    return {"category": category, "surface": quote, "start": start, "end": end, "score": float(score)}


def unique_positions(annotations):
    best = {}
    for ann in annotations:
        key = ann["start"], ann["end"], ann["category"]
        if key not in best or ann["score"] > best[key]["score"]:
            best[key] = ann
    return [best[key] for key in sorted(best)]


def overlaps(start, end, ranges):
    return any(start < right and left < end for left, right in ranges)


def best_phrases(candidates, cap):
    best = {}
    for key, ann in candidates:
        rank = (ann["score"], -ann["start"], -ann["end"])
        if key not in best or rank > best[key][0]:
            best[key] = (rank, ann)
    return sorted(best.values(), key=lambda item: item[0], reverse=True)[:cap]


def finalize(doc, annotations, cap):
    text = doc["text"]
    intervals = doc["segments"] + doc["continuation"]
    candidates = {category: [] for category in CATEGORIES}
    for ann in annotations:
        category, quote, start, end, score = (
            ann[key] for key in ("category", "surface", "start", "end", "score")
        )
        interval = next(((lo, hi) for lo, hi in intervals if lo <= start < end <= hi), None)
        if (category not in candidates or not math.isfinite(score) or not 0 <= score <= 1
                or not normalize_text(quote) or interval is None or text[start:end] != quote):
            raise ValueError(f"{doc['article_id']}: invalid model span {ann}")
        ann, change = clean_span(ann, text, interval[1])
        if ann is None:
            continue
        start, end, correction = integrity_span(text, ann["start"], ann["end"], category, *interval)
        if start is None or ((change or correction) and not eligible_phrase(text, start, end, category)):
            continue
        if correction:
            ann = record(text, category, start, end, score)
        candidates[category].append((normalize_text(ann["surface"]), ann))

    kept = []
    for items in candidates.values():
        wanted = {normalize_text(ann["surface"]) for _, ann in best_phrases(items, cap)}
        available = [(key, ann) for key, ann in items
                     if key in wanted and not overlaps(ann["start"], ann["end"], doc["excluded"])]
        for _, ann in best_phrases(available, cap):
            if not OCR_PREFIX.fullmatch(ann["surface"]):
                kept.append({k: ann[k] for k in ("category", "surface", "start", "end")})
    kept.sort(key=lambda ann: (ann["start"], ann["end"], ann["category"]))
    return {"article_id": doc["article_id"], "annotations": kept}


def source_map(source):
    """Apply light normalization with source offsets for positional evaluation."""
    chars, starts, ends = [], [], []
    start = 0
    nfc = unicodedata.is_normalized("NFC", source)
    for end in range(1, len(source) + 1):
        if not nfc and end < len(source) and unicodedata.combining(source[end]):
            continue
        for char in unicodedata.normalize("NFC", source[start:end]).translate(_TRANSLATION).casefold():
            if char.isspace():
                if not chars:
                    continue
                if chars[-1] == " ":
                    ends[-1] = end
                    continue
                char = " "
            chars.append(char)
            starts.append(start)
            ends.append(end)
        start = end
    return "".join(chars), starts, ends


def first_whole_span(mapped, phrase):
    if not phrase:
        return None
    text, starts, ends = mapped

    def word(char):
        return char.isalnum() or char == "_"

    at = text.find(phrase)
    while at >= 0:
        end = at + len(phrase)
        prefix_cut = at > 0 and (starts[at - 1] == starts[at] or (word(phrase[0]) and word(text[at - 1])))
        suffix_cut = end < len(text) and (starts[end] == starts[end - 1] or (word(phrase[-1]) and word(text[end])))
        if not prefix_cut and not suffix_cut:
            return starts[at], ends[end - 1]
        at = text.find(phrase, at + 1)
    return None


def phrases_by_category(row):
    return {
        category: {normalize_text(ann["surface"]) for ann in row["annotations"] if ann["category"] == category}
        for category in CATEGORIES
    }


def evaluate(corpus, reference, predictions):
    ids = [row["article_id"] for row in corpus]
    if any([row["article_id"] for row in rows] != ids for rows in (reference, predictions)):
        raise ValueError("Reference and predictions must cover the same ordered articles")
    groups = []
    for doc, gold, predictions_row in zip(corpus, reference, predictions, strict=True):
        mapped = source_map(doc["text"])
        expected = phrases_by_category(gold)
        proposed = phrases_by_category(predictions_row)
        for category in CATEGORIES:
            left, right = expected[category], proposed[category]
            exact = len(left & right)
            left_spans = {first_whole_span(mapped, phrase) for phrase in left} - {None}
            right_spans = {first_whole_span(mapped, phrase) for phrase in right} - {None}
            overlap = _maximum_matching({(span,) for span in left_spans}, {(span,) for span in right_spans}, 0.5)
            span_exact = len(left_spans & right_spans)
            groups.append({
                "article_id": doc["article_id"], "category": category,
                "exact": _counts(exact, len(right) - exact, len(left) - exact),
                "span_exact": _counts(span_exact, len(right) - span_exact, len(left) - span_exact),
                "span_overlap": _counts(overlap, len(right) - overlap, len(left) - overlap),
            })

    def summarize(rows):
        result = {}
        for name in ("exact", "span_exact", "span_overlap"):
            scores = [row[name] for row in rows]
            counts = _counts(*(sum(score[key] for score in scores) for key in ("tp", "fp", "fn")))
            defined = [score["f1"] for score in scores if score["f1"] is not None]
            result[name] = dict(counts, macroF1=sum(defined) / len(defined) if defined else None)
        return result

    return {
        "overall": summarize(groups),
        "by_category": {c: summarize([row for row in groups if row["category"] == c]) for c in CATEGORIES},
        "by_article": {i: summarize([row for row in groups if row["article_id"] == i]) for i in ids},
        "groups": groups,
    }
