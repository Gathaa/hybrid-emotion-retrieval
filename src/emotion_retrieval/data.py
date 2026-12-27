"""Download, clean and relabel GoEmotions."""

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
)
SPLITS = ("train", "dev", "test")

EMOTIONS = (
    "admiration amusement anger annoyance approval caring confusion curiosity desire "
    "disappointment disapproval disgust embarrassment excitement fear gratitude grief joy love "
    "nervousness optimism pride realization relief remorse sadness surprise neutral"
).split()

# Groupings published with the dataset (ekman_mapping.json and sentiment_mapping.json).
EKMAN = {
    "anger": "anger annoyance disapproval",
    "disgust": "disgust",
    "fear": "fear nervousness",
    "joy": "joy amusement approval excitement gratitude love optimism relief pride admiration "
    "desire caring",
    "sadness": "sadness disappointment embarrassment grief remorse",
    "surprise": "surprise realization confusion curiosity",
    "neutral": "neutral",
}
SENTIMENT = {
    "positive": "amusement excitement joy love desire optimism caring pride admiration gratitude "
    "relief approval",
    "negative": "fear nervousness remorse embarrassment disappointment sadness grief disgust anger "
    "annoyance disapproval",
    "ambiguous": "realization surprise curiosity confusion",
    "neutral": "neutral",
}


def _invert(groups: dict[str, str]) -> dict[str, str]:
    return {fine: coarse for coarse, members in groups.items() for fine in members.split()}


TAXONOMIES: dict[str, dict[str, str]] = {
    "emotion": {e: e for e in EMOTIONS},
    "ekman": _invert(EKMAN),
    "sentiment": _invert(SENTIMENT),
}


@dataclass(frozen=True)
class Split:
    texts: list[str]
    labels: list[str]  # fine-grained emotion names

    def relabel(self, taxonomy: str) -> list[str]:
        mapping = TAXONOMIES[taxonomy]
        return [mapping[label] for label in self.labels]

    def __len__(self) -> int:
        return len(self.texts)


def normalise(text: str) -> str:
    """Key used to detect duplicates: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def parse_tsv(content: str) -> Split:
    """Keep single-label rows only, so every example has one unambiguous target."""
    texts, labels = [], []
    for line in content.splitlines():
        text, ids, _comment_id = line.rsplit("\t", 2)
        if "," in ids:
            continue
        texts.append(text)
        labels.append(EMOTIONS[int(ids)])
    return Split(texts, labels)


def remove_leakage(index: Split, held_out: list[Split]) -> tuple[Split, int]:
    """Drop index rows whose normalised text also appears in a held-out split."""
    seen = {normalise(t) for split in held_out for t in split.texts}
    kept = [
        (t, y) for t, y in zip(index.texts, index.labels, strict=True) if normalise(t) not in seen
    ]
    clean = Split([t for t, _ in kept], [y for _, y in kept])
    return clean, len(index) - len(clean)


def download(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        target = directory / f"{split}.tsv"
        if not target.exists():
            with urllib.request.urlopen(f"{BASE_URL}/{split}.tsv", timeout=60) as response:
                target.write_bytes(response.read())


def load(directory: Path) -> tuple[Split, Split, Split, int]:
    """Return train, dev, test and the number of leaking training rows removed."""
    download(directory)
    train, dev, test = (
        parse_tsv((directory / f"{s}.tsv").read_text(encoding="utf-8")) for s in SPLITS
    )
    train, removed = remove_leakage(train, [dev, test])
    return train, dev, test, removed
