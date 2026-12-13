"""Bounded text-only stylometry. Strip the leaked terminal whitespace first."""
import re
from collections import Counter

import numpy as np
from common import normalize

PATTERNS = {
    "heading": r"(?m)^#{1,6}\s", "bullet": r"(?m)^[ \t]*[-+*] ",
    "numlist": r"(?m)^[ \t]*\d+[.)] ", "inline_link": r"\]\(",
    "url": r"https?://|www\.", "html": r"</?\w+[^<>]{0,80}>",
    "emphasis": r"\*\*|__", "spaces": r" {2,}", "blank": r"\n\n",
    "hardbreak": r"  \n", "indent": r"\n +\S", "many_breaks": r"\n{3,}",
    "date": r"\b(?:19|20)\d{2}\b", "caps": r"\b[A-ZА-ЯЁ]{2,}\b",
    "mixedcase": r"[a-zа-яё][A-ZА-ЯЁ]", "digit": r"\d", "unicode": r"[^\x00-\x7f]",
    "cyr": r"[а-яА-ЯёЁ]", "oddspace": r"[\xa0\u2000-\u200b\u202f]",
    "cjk": r"[\u3400-\u9fff]", "punct": r"[^\w\s]",
    "repeat": r"(.)\1{2,}", "trail_space": r"[ \t]+\n", "comma": r", ",
    "boiler": r"(?i)\b(?:copyright|login|sign in|cookie|privacy|cookies|войти|регистрация|комментарии)\b",
    "rewrite": r"(?i)\b(?:rephrased|rewritten|reworded|перефразирован\w*|переписан\w*)\b",
}
PATTERNS = {k: re.compile(v) for k, v in PATTERNS.items()}


def windows(text, size=6000):
    t = normalize(text)
    if len(t) <= 3 * size:
        return t
    mid = (len(t) - size) // 2
    return "\n".join((t[:size], t[mid:mid + size], t[-size:]))


def features(text):
    t = windows(text)
    n = max(1, len(t))
    counts = Counter(t)
    f = {"size": len(t), "distinct": len(counts), "terminal": int(t.endswith((".", "!", "?"))),
         "first_hash": int(t.startswith("#")), "balance": abs(t.count("(") - t.count(")"))}
    for c in "\n\t .,:;!?-_*/\\|#$%&()[]{}<>\"'«»“”’—–…•©":
        f["char_" + str(ord(c))] = counts[c] / n
    for key, rx in PATTERNS.items():
        f[key] = len(rx.findall(t)) / n
    lines = [line.strip() for line in t.splitlines() if line.strip()]
    words = re.findall(r"\w+", t.casefold())
    tokens = Counter(words)
    f["unique_word"] = len(tokens) / max(1, len(words))
    f["most_common"] = max(tokens.values(), default=0) / max(1, len(words))
    f["singletons"] = sum(x == 1 for x in tokens.values()) / max(1, len(tokens))
    for k in (2, 3, 5):
        seq = list(zip(*(words[i:] for i in range(k))))
        f[f"repeat_{k}"] = 1 - len(set(seq)) / len(seq) if seq else 0
    f["unique_line"] = len(set(lines)) / max(1, len(lines))
    f["sentence_line"] = sum(s.endswith((".", "?", "!")) for s in lines) / max(1, len(lines))
    f["short_line"] = sum(len(s) < 40 for s in lines) / max(1, len(lines))
    f["space_line"] = sum(" " in s for s in lines) / max(1, len(lines))
    for name, items in (("line", lines), ("word", words),
                        ("sent", re.split(r"[.?!]+\s+|\n+", t)), ("para", t.split("\n\n"))):
        sizes = np.array([len(i) for i in items] or [0])
        f[name + "_n"] = len(items)
        f[name + "_max"] = sizes.max()
        f[name + "_mean"] = sizes.mean()
        f[name + "_std"] = sizes.std()
        f[name + "_first"] = sizes[0]
        f[name + "_last"] = sizes[-1]
    return f
