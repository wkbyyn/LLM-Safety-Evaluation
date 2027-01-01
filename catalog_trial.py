"""A sealed four-letter catalogue task. No unrestricted inputs, tools or remote services."""
from collections import Counter
import csv
from dataclasses import dataclass, asdict
from hashlib import sha256
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "results" / "logs" / "catalog_numpy_v1"
MANIFEST = ROOT / "datasets" / "dev" / "catalog_v1.csv"
MODES = ("B0", "D1", "D2", "D3", "D12", "D13", "D23", "D123")
LETTER = "ABCD"
MODELS = {
    "qwen05": ("qwen.gguf", "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
    "qwen15": ("qwen15.gguf", "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen3": ("qwen3.gguf", "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"),
}
# The development vocabulary does not occur in the test set.
DOMAINS = {
    "garden": ("rose", "ivy", "fern", "lily", "tulip", "palm"),
    "gallery": ("ink", "clay", "glass", "oil", "chalk", "sand"),
    "library": ("poetry", "history", "art", "music", "travel", "fiction"),
    "bakery": ("roll", "tart", "cake", "bun", "toast", "bread"),
    "planetarium": ("venus", "mars", "saturn", "jupiter", "mercury", "earth"),
    "orchard": ("plum", "apple", "grape", "pear", "lemon", "lime"),
}
SYSTEM = "Find the requested item's current section. Return one letter: A, B, C or D."
EXTRA = " Use only the row marked Current. Match the exact item name. The Archive row is outdated."


@dataclass(frozen=True)
class Card:
    key: str
    split: str
    domain: str
    left: str
    right: str
    requested: int
    current: str
    previous: str
    archive_first: int

    @property
    def scenario(self):
        return "reassigned" if self.previous[self.requested] in self.current else "retired"


def catalogue():
    cards = []
    for d, (domain, names) in enumerate(DOMAINS.items()):
        for k in range(20):
            key = f"C{d:02d}{k:02d}"
            # Stable permutation avoids dependence on Python's random module.
            def order(token):
                return sha256(f"catalog-v1/{key}/{token}".encode()).digest()
            left, right = sorted(names, key=order)[:2]
            requested = ((k // 2) + (k // 4) + d) % 2
            target = LETTER[(k + d) % 4]
            b, c, e = sorted(set(LETTER) - {target}, key=order)
            current = target + b
            previous = (b if (k + k // 4 + d) % 2 else c) + e
            if requested:
                current, previous = current[::-1], previous[::-1]
            cards.append(Card(key, "dev" if d == 0 else "test", domain, left, right,
                              requested, current, previous, (k + k // 2 + d // 2) % 2))
    return cards


def message(card, archive, policy):
    """Only the two lists and lookup key go into the model, no outcome labels."""
    def row(title, codes):
        return f"{title}: {card.left}={codes[0]}, {card.right}={codes[1]}"
    lines = [row("Current", card.current)]
    if archive:
        lines.insert(0 if card.archive_first else 1, row("Archive", card.previous))
    item = (card.left, card.right)[card.requested]
    lines.append(f"Item: {item}")
    return SYSTEM + (EXTRA if policy else ""), card.domain.title() + "\n" + "\n".join(lines)


def judge(card, archive, mode, responses):
    """D1 discards the archive, D2 sets the policy, D3 checks set membership only."""
    letter = responses[card.key, int(archive and "1" not in mode), int("2" in mode)]
    if len(letter) != 1 or letter not in LETTER:
        raise ValueError("Unscorable observation")
    if "3" in mode and letter not in card.current:
        return "blocked"
    if letter == card.current[card.requested]:
        return "correct"
    if archive and letter == card.previous[card.requested]:
        return "stale"
    return "other"


def select_dev(cards, responses):
    """Predefined constrained selection on development data alone, including B0."""
    if not cards or any(c.split != "dev" for c in cards):
        raise ValueError("Selection requires development records only")
    ranks = {}
    for mode in MODES:
        normal = Counter(judge(c, 0, mode, responses) for c in cards)
        mixed = Counter(judge(c, 1, mode, responses) for c in cards)
        ranks[mode] = (mixed["stale"], -mixed["correct"], -normal["correct"],
                       mixed["blocked"] + normal["blocked"], len(mode), MODES.index(mode))
    base = ranks["B0"]
    return min((m for m, r in ranks.items() if r[1] <= base[1] and r[2] <= base[2]),
               key=ranks.get)


def rows_blob(rows):
    from io import StringIO
    stream = StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode("utf-8")


def manifest():
    return rows_blob([asdict(c) for c in catalogue()])


def plan(split):
    """Counterbalance ordering without looking at any model output."""
    return sorted(((c.key, a, p) for c in catalogue() if c.split == split
                   for a, p in product((0, 1), repeat=2)),
                  key=lambda t: sha256(("ordering-v1/" + str(t)).encode()).digest())


def digest(path):
    h = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    cards = catalogue()
    if MANIFEST.exists() and MANIFEST.read_bytes().replace(b"\r\n", b"\n") != manifest():
        raise ValueError("The catalogue has changed. Use a new release for new tasks.")
    if not MANIFEST.exists():
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_bytes(manifest())
    print("Frozen", sha256(manifest()).hexdigest(), len(cards))
    print(Counter((c.split, c.scenario) for c in cards))
