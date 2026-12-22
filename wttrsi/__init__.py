"""wttrsi - reference implementation for the ACL 2027 WTT-RSI submission.

The package contains the four artefacts the paper releases:

* :mod:`wttrsi.tree`       the typed, weighted world-task decision tree
* :mod:`wttrsi.growth`     five growth operators and (I1)-(I5)
* :mod:`wttrsi.templates`  template counts and the S/J/C taxonomy
* :mod:`wttrsi.scorer`     GATES (evidence, adversary, aggregation, Shapley, gate)
* :mod:`wttrsi.seed`       the deployed seed tree T0 (124 nodes / 44 leaves)
* :mod:`wttrsi.sim`        the controlled simulation of Appendix L
"""

from .tree import Node, Tree  # noqa: F401
from .seed import build_seed, uniform_schedule  # noqa: F401
from .templates import classify, counts, lca, verify_taxonomy  # noqa: F401
from .scorer import GATESConfig, score  # noqa: F401
from .growth import Budgets, commit, insert_step, prune, ramify, sprout, graft  # noqa: F401
from . import io  # noqa: F401

__all__ = [
    "Tree", "Node", "build_seed", "uniform_schedule", "counts", "classify", "lca",
    "verify_taxonomy", "GATESConfig", "score", "Budgets", "commit", "insert_step",
    "prune", "ramify", "sprout", "graft", "io",
]
__version__ = "0.1.0"
