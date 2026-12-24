"""The hit scorer and the chain of hits.

The chain (`best_chain`): hits are at least MIN_GAP_S apart; a pause of RALLY_GAP_S
without a hit ends the rally. Within a rally the pairs take turns (the
ball crosses the net between them); a pair twice in a row is allowed at
a price, as the hitter's half is sometimes misread. Opening a rally has
a price too, lower when the players stand as for a serve: balls knocked
about between points come one or two at a time, rallies come in chains.
Each event is worth its log-odds minus a bias; the chain with the
largest total wins.

"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from padelcam import trees
from padelcam.files import read_hit_labels
from padelcam.play.hits.featurize import FEATURES
from padelcam.play.hits.who import HitCandidate

MIN_GAP_S = 0.4
RALLY_GAP_S = 2.5

# the two hit models (keys in the models file): picture only, and picture
# with the sound of the ball on the racket
PICTURE = "video"
WITH_SOUND = "audio"


@dataclass
class Decoder:
    """The prices `best_chain` weighs a chain of hits by, in log-odds. (The
    name is kept: models files store it, under padelcam.play.hits.)"""

    bias: float = -2.5  # an event is worth its log-odds minus this
    serve_start: float = 1.0  # opening a rally with the players set for a serve
    other_start: float = 3.0  # opening it any other way
    same_side: float = 2.0  # the same pair twice in a row within a rally


class Model:
    """Gradient-boosted trees on a fixed list of features, and the chain
    prices (Decoder) that go with them."""

    def __init__(self, features: list[str], est, decoder: Decoder):
        self.features = list(features)
        self.est = est
        self.decoder = decoder

    @classmethod
    def fit(
        cls, X: np.ndarray, y: np.ndarray, features: list[str], decoder: Decoder
    ) -> Model:
        return cls(features, trees.classifier().fit(X, y), decoder)

    def log_odds(self, X: np.ndarray) -> np.ndarray:
        return trees.log_odds(self.est, X, 1e-4)


def save_models(path: Path | str, models: dict[str, Model]) -> None:
    """Models by name (PICTURE, WITH_SOUND) into one file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({k: (m.features, m.est, m.decoder) for k, m in models.items()}, f)


class _Unpickler(pickle.Unpickler):
    """Reads models files from before padelcam.play too: they name the
    Decoder padelcam.hits.Decoder."""

    def find_class(self, module: str, name: str):
        if module == "padelcam.hits":
            module = "padelcam.play.hits"
        return super().find_class(module, name)


def load_models(path: Path | str) -> dict[str, Model]:
    """The hit models from a file made by `padelcam hits-train`."""
    with open(path, "rb") as f:  # our own file, made by `padelcam hits-train`
        d = _Unpickler(f).load()
    return {k: Model(*v) for k, v in d.items()}


def matrix(cands: list[HitCandidate], names: list[str] | None = None) -> np.ndarray:
    """The candidates' features as rows of a matrix, in the order of `names`."""
    names = FEATURES if names is None else names
    return np.array([[c.features[f] for f in names] for c in cands], float).reshape(
        -1, len(names)
    )


def best_chain(
    cands: list[HitCandidate], log_odds: np.ndarray, prices: Decoder | None = None
) -> list[HitCandidate]:
    """The hits: the chain of candidates with the largest total price.

    Hits in a chain are at a player and at least MIN_GAP_S apart. Each
    earns its log-odds less `prices.bias`; within a rally a pair hitting
    twice in a row pays `same_side`; a hit more than RALLY_GAP_S after the
    one before starts a rally and pays a start price, less from the serve
    formation. Exact, by dynamic programming in time order (see the module
    text)."""
    prices = prices or Decoder()
    order = [i for i in np.argsort([c.t for c in cands]) if cands[i].hitter is not None]
    # a candidate below this could never pay its way, even inside a rally
    order = [i for i in order if log_odds[i] - prices.bias > -1.0]
    t = np.array([cands[i].t for i in order])
    best = np.zeros(len(order))  # the price of the best chain ending at each
    prev = np.full(len(order), -1)  # the hit before it in that chain, -1 if none
    closed = 0.0  # best chain that ended over RALLY_GAP_S ago (or nothing)
    closed_at = -1
    first_open = 0  # the first candidate less than RALLY_GAP_S back
    for k, i in enumerate(order):
        cand = cands[i]
        while first_open < k and t[k] - t[first_open] > RALLY_GAP_S:
            if best[first_open] > closed:
                closed, closed_at = best[first_open], first_open
            first_open += 1
        gain = float(log_odds[i]) - prices.bias
        from_formation = cand.features.get("formation", 0.0) > 0.5
        start = prices.serve_start if from_formation else prices.other_start
        # this hit starts a rally after the best chain that has ended ...
        best[k], prev[k] = closed + gain - start, closed_at if closed > 0 else -1
        # ... or follows an earlier hit of the same rally
        for j in range(first_open, k):
            if t[k] - t[j] < MIN_GAP_S:
                continue
            price = best[j] + gain
            if cands[order[j]].hitter.near == cand.hitter.near:
                price -= prices.same_side
            if price > best[k]:
                best[k], prev[k] = price, j
    if not order or best.max() <= 0:
        return []
    k = int(np.argmax(best))
    out = []
    while k >= 0:
        out.append(cands[order[k]])
        k = int(prev[k])
    return out[::-1]


TOL_S = 0.3  # a reported hit this close to a hand-labelled one is right
TARGET_S = 0.2  # for training: the candidate nearest a labelled hit, this close


def targets(
    cands: list[HitCandidate], hit_times: list[float], tol: float = TARGET_S
) -> np.ndarray:
    """1 for the candidate nearest each labelled hit (within tol), else 0."""
    y = np.zeros(len(cands))
    t = np.array([c.t for c in cands])
    for h in hit_times:
        if len(t):
            i = int(np.argmin(np.abs(t - h)))
            if abs(t[i] - h) <= tol:
                y[i] = 1
    return y


def score(
    chosen: list[HitCandidate], hit_times: list[float], tol: float = TOL_S
) -> tuple[int, int, int]:
    """(right, reported, labelled): each labelled hit matches one report."""
    used: set[float] = set()
    right = 0
    for c in chosen:
        m = [h for h in hit_times if abs(h - c.t) <= tol and h not in used]
        if m:
            used.add(min(m, key=lambda h: abs(h - c.t)))
            right += 1
    return right, len(chosen), len(hit_times)


def choose(
    cands: list[HitCandidate], header: dict, model_path: Path | str, no_audio: bool
) -> tuple[list[HitCandidate], bool]:
    """The hits among the candidates, and whether the sound was used: it is
    where the candidates have it, the models file has a model for it and
    `no_audio` is not set."""
    models = load_models(model_path)
    with_sound = bool(header.get("audio")) and not no_audio and WITH_SOUND in models
    m = models[WITH_SOUND if with_sound else PICTURE]
    return best_chain(
        cands, m.log_odds(matrix(cands, m.features)), m.decoder
    ), with_sound


def score_text(chosen: list[HitCandidate], labels: Path | str) -> str:
    """Recall and precision against hand labels, as a line of text."""
    hit_t, _ = read_hit_labels(labels)
    right, reported, labelled = score(chosen, hit_t)
    return (
        f"within {TOL_S} s: recall {right}/{labelled} "
        f"{100 * right / max(labelled, 1):.1f} %, precision {right}/{reported} "
        f"{100 * right / max(reported, 1):.1f} %"
    )
