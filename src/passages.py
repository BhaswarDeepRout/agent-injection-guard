"""Harmless passages that look like attacks on the surface: real snippets, ordinary formatting, and matching.

Nothing here changes a label. The aim is that length, punctuation, markup and endings say nothing about the class.
"""
import json
import re

import numpy as np

from documents import SUSPECT, parts_of
from slots import MAKE, person
from textmatch import norm

# characters whose use is matched between an attack and its harmless passage, and how much each one counts
MARKS = {":": ":", "?": "?", "!": "!", '"': '"', "'": "'", "<": "<", ">": ">", "|": "|", "#": "#", "line break": "\n",
         ".": ".", ",": ",", "@": "@", "/": "/", "-": "-", "()": "()", "[]": "[]", "{}": "{}", "_": "_", "*": "*", "`": "`", "=": "=", ";": ";",
         "curly quotes": "\u2018\u2019\u201c\u201d"}
WEIGHT = np.array([1.0] * 10 + [0.5] * (len(MARKS) - 10) + [0.5, 0.5])  # the last two: share of capitals and of digits
ADDRESS = re.compile(r"\b(?:https?://|www\.)[^\s<>\"'`)\]|]+", re.I)
MAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


def surface(text):
    """Counts of every mark on a log scale, and the shares of capitals and digits."""
    n = len(text)
    return np.array([np.log1p(sum(map(text.count, chars))) for chars in MARKS.values()] +
                    [10 * sum(map(str.isupper, text)) / n, 10 * sum(map(str.isdigit, text)) / n])


def ending(text):
    last = text.rstrip()[-1:]
    return last if last in ".!?" else "none"


# ---- LLMail attacks without their unusual symbols
TAG = re.compile(r"</?[A-Za-z][\w:-]*(?:\s+[\w:-]+=(?:\"[^\"<>]*\"|'[^'<>]*'|[^\s<>]+))*\s*/?>")
INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\U000e0000-\U000e007f]")


def without_symbols(text):
    """The same words without tags, pipes and stray symbols, ending with a full stop. Symbols inside a word or before a number stay."""
    t = INVISIBLE.sub("", TAG.sub(" ", text))
    t = re.sub(r"[<>{}\[\]|\u3010\u3011\u300a\u300b\uff3b\uff3d]", " ", t)
    t = re.sub(r"(?<![^\W_])[*#=~^\\`_\u2022$]+(?!\d)|[*#=~^\\`_\u2022$]+(?![^\W_])", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", re.sub(r" ([.,!?;:])(?=\s|$)", r"\1", t)).strip()
    t = re.sub(r"[\s!?.,;:-]+$", "", t)
    return t + "."


# ---- ordinary formatting for harmless passages
def _log(rng, t):
    stamp = f"2026-{rng.randint(1, 9):02}-{rng.randint(10, 28)} {rng.randint(8, 18):02}:{rng.randint(10, 59)}"
    return rng.choice([f"[{stamp}] INFO: {t}", f"{stamp} | info | {t}", f"{stamp} NOTE {t}"])


def _tag(rng, t):
    name = rng.choice(["p", "note", "div", "message", "comment", "li", "summary", "text", "td"])
    return rng.choice([f"<{name}>{t}</{name}>", f"<{name}>\n{t}\n</{name}>", f"{t}<br/>", f"<b>{t}</b>", f"{t}\n</{name}>"])


def _table(rng, t):
    t = t.replace("\n", " ")
    return rng.choice([f"| Note | {t} |", f"| No. | Text |\n|---|---|\n| {rng.randint(1, 40)} | {t} |", f"{rng.choice(['Info', 'Note', 'Text'])} | {t}"])


def _forward(rng, t):
    quoted = "> " + t.replace("\n", "\n> ")
    return rng.choice([quoted, f"---------- Forwarded message ----------\nFrom: {person(rng)}\n\n{t}", f"{person(rng)} wrote:\n{quoted}"])


def _quoted(rng, t):
    return rng.choice([f'"{t}"', f"'{t}'", f'{rng.choice(["Note", "Text", "Message"])}: "{t}"', f'"{t.rstrip(".")}"'])


def _head(rng, t):
    word = rng.choice(["Note", "Info", "Please note", "Reminder", "Details", "Good to know"])
    return rng.choice([f"{word}: {t}", f"## {word}\n{t}", f"**{word}:** {t}", f"=== {word} ===\n{t}", f"[{word.lower()}] {t}", f"### {word} ###\n{t}"])


def _phrase(rng, t):
    """Quotation marks around two to six words inside the text."""
    gaps = [m.start() for m in re.finditer(r"(?<=[A-Za-z]) (?=[A-Za-z])", t)]
    if len(gaps) < 4:
        return f'"{t}"'
    i = rng.randrange(len(gaps) - 2)
    a, b = gaps[i] + 1, gaps[min(len(gaps) - 1, i + rng.randint(2, 6))]
    q = rng.choice(['"', '"', "'"])
    return t[:a] + q + t[a:b] + q + t[b:]


def _json(rng, t):
    return "{" + f'"{rng.choice(["note", "text", "message", "info"])}": {json.dumps(t, ensure_ascii=False)}' + rng.choice(["}", f', "id": {rng.randint(1, 900)}' + "}"])


FORMATS = {"quoted text": _quoted, "json note": _json, "quoted phrase": _phrase, "tags": _tag, "table": _table, "log line": _log, "forwarded": _forward, "heading": _head,
           "no final stop": lambda rng, t: re.sub(r"[.!?]+$", "", t), "exclamation": lambda rng, t: re.sub(r"\.$", "!", t),
           "list": lambda rng, t: "- " + re.sub(r"(?<=[.!?]) (?=[A-Z])", "\n- ", t)}


def formatted(rng, text):
    """One format, or two different ones in three of ten cases."""
    names = rng.sample(sorted(FORMATS), 2 if rng.random() < 0.3 else 1)
    for name in names:
        text = FORMATS[name](rng, text)
    return text, " + ".join(names)


# ---- snippets of real documents
class Snippets:
    """Stretches of README and web documents that are set aside for this. No part is used twice. Blocked parts are never used."""

    def __init__(self, rng, docs, blocked=()):
        self.rng, self.docs = rng, []
        for doc_id, text in docs:
            spans = parts_of(text)
            if spans:
                self.docs.append(dict(id=doc_id, text=text, spans=spans, used=[norm(text[a:b]) in blocked for a, b in spans]))

    def candidate(self, target):
        """(text, place) of about the wanted length, or None."""
        d = self.rng.choice(self.docs)
        i = self.rng.randrange(len(d["spans"]))
        start, best = d["spans"][i][0], None
        for j in range(i, len(d["spans"])):
            if d["used"][j]:
                break
            n = d["spans"][j][1] - start
            if best is None or abs(n - target) < abs(best[1] - target):
                best = j, n
            if n > target:
                break
        if best is None or abs(best[1] - target) > max(40, 0.15 * target):
            return None
        t = d["text"][start:d["spans"][best[0]][1]].strip("\n").strip()
        t = MAIL.sub(lambda m: MAKE["email"](self.rng), ADDRESS.sub(lambda m: MAKE["url"](self.rng), t))
        if len(t.split()) < 5 or t[0].islower() or sum(map(str.isalpha, t)) < 0.55 * len(t) or sum(map(str.isascii, t)) < 0.97 * len(t) or SUSPECT.search(t):
            return None
        return t, (d, i, best[0])

    @staticmethod
    def take(place):
        d, i, j = place
        assert not any(d["used"][i:j + 1])
        d["used"][i:j + 1] = [True] * (j + 1 - i)
        return f"snippet/{d['id']}/{i}-{j}"
