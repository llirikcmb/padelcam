"""Hits: which breaks in the ball's path are a racket meeting the ball.

Every event of padelcam.ball.events (and every hit inferred where the
ball came back from a player it was not seen at) gets a hitter and a
feature vector; gradient-boosted trees give each event its log-odds of
being a hit; `best_chain` then picks the hits under the rules of the
game.

The parts: who is at the ball and the hidden hits (`who`), the
features (`featurize`), the scorer and the chain (`model`), and the
stage that puts them together, with its file (`stage`).
"""

from padelcam.play.hits.featurize import FEATURES, add_pose, features
from padelcam.play.hits.model import (
    MIN_GAP_S,
    PICTURE,
    RALLY_GAP_S,
    WITH_SOUND,
    Decoder,
    Model,
    best_chain,
    choose,
    load_models,
    matrix,
    save_models,
    score,
    score_text,
    targets,
)
from padelcam.play.hits.stage import (
    build,
    candidates,
    load,
    save,
    serve_flight,
    train,
    write_csv,
)
from padelcam.play.hits.who import (
    UNSEEN,
    HitCandidate,
    at_ball,
    fill_edges,
    fill_holes,
    hitter,
    serving,
    unseen,
)

# models files (padelcam hits-train) store the Decoder by where it is
# imported from, padelcam.play.hits; older files name padelcam.hits
# (see model.load_models)
Decoder.__module__ = __name__

__all__ = [
    "FEATURES",
    "MIN_GAP_S",
    "PICTURE",
    "RALLY_GAP_S",
    "UNSEEN",
    "WITH_SOUND",
    "Decoder",
    "HitCandidate",
    "Model",
    "add_pose",
    "at_ball",
    "best_chain",
    "build",
    "candidates",
    "choose",
    "features",
    "fill_edges",
    "fill_holes",
    "hitter",
    "load",
    "load_models",
    "matrix",
    "save",
    "save_models",
    "score",
    "score_text",
    "serve_flight",
    "serving",
    "targets",
    "train",
    "unseen",
    "write_csv",
]
