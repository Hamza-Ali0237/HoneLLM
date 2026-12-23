"""Near-duplicate checks between training problems and the sets they must stay away from.

Every hit counts. False alarms are not rescued, because there are more problems than needed.
"""

import ast
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

GRAM = 10  # any shared run of this many words
SMALL_GRAM, CONTAINMENT = 5, 0.5  # or this share of the other problem's shorter runs
NEAREST = 5  # behaviour check: how many of the closest problems are tried
INPUTS = 8  # and how many of a benchmark's inputs


@dataclass
class Item:
    id: str
    group: str  # which set it belongs to
    text: str
    entry: str
    tests: str = ""  # asserts that call `entry`, for the behaviour check


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def grams(tokens, n):
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def plain_name(name):
    return name.lower().replace("_", "")


class Index:
    """Text rules against a fixed list of items."""

    def __init__(self, items, gram=GRAM):
        self.gram = gram
        self.items = items
        self.long, self.small = defaultdict(set), defaultdict(set)
        self.names, self.size = defaultdict(set), {}
        for i, item in enumerate(items):
            w = words(item.text)
            for g in grams(w, gram):
                self.long[g].add(i)
            small = grams(w, SMALL_GRAM)
            self.size[i] = len(small)
            for g in small:
                self.small[g].add(i)
            if item.entry:
                self.names[plain_name(item.entry)].add(i)

    def hits(self, text, entry):
        """{(rule, group), ...} for every rule that fires."""
        w = words(text)
        found = {("long run", i) for g in grams(w, self.gram) & self.long.keys() for i in self.long[g]}
        shared = Counter(i for g in grams(w, SMALL_GRAM) & self.small.keys() for i in self.small[g])
        found |= {("containment", i) for i, n in shared.items() if n >= CONTAINMENT * self.size[i]}
        found |= {("function name", i) for i in self.names.get(plain_name(entry), ())}
        return {(rule, self.items[i].group) for rule, i in found}


def nearest(texts, items, k=NEAREST):
    """For each text, the k most similar items that have tests, by TF-IDF."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    items = [x for x in items if x.tests]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    # function names carry meaning, so they are split into words and added
    own = vec.fit_transform([f"{x.text} {x.entry.replace('_', ' ')}" for x in items])
    scores = (vec.transform(texts) @ own.T).toarray()
    return [[items[j] for j in row.argsort()[::-1][:k] if row[j] > 0] for row in scores]


def behaves_like(item, entry):
    """A test that passes when function `entry` also solves `item`."""
    return f"exec({item.tests!r}, {{**globals(), {item.entry!r}: {entry}}})"


def shorten(script, keep=INPUTS):
    """A benchmark script with only its first inputs. The behaviour check does not need the rest."""
    tree = ast.parse(script)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("inputs", "results"):
            if not isinstance(node.value, ast.List):
                return None
            node.value.elts = node.value.elts[:keep]
    return ast.unparse(tree)
