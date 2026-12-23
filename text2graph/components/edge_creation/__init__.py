"""Components that connect nodes.

- `KNNEdgeCreator` (`knn_edge_creator`): each node to its most similar nodes of
  the same type.
- `HeteroKNNEdgeCreator` (`hetero_knn_edge_creator`): each node of one type to
  its most similar nodes of another (or the same) type, with similarities as
  edge weights.
- `PreComputedEdges` (`pre_computed_edges`): edges that already exist, e.g. the
  ones that come with a dataset.
"""

from .knn import KNNEdgeCreator
from .hetero_knn import HeteroKNNEdgeCreator
from .pre_computed import PreComputedEdges

__all__ = [
    'KNNEdgeCreator',
    'HeteroKNNEdgeCreator',
    'PreComputedEdges',
]
