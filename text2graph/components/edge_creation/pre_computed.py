from ..component import Component
from ..component_registry import register_component

import torch

from torch_geometric.data import HeteroData
from torch_geometric.utils import to_undirected


@register_component('pre_computed_edges')
class PreComputedEdges(Component):
    """Connects nodes of the same type with pre-computed edges. They 
    replace any existing edges of the node type.

    On a homogeneous `Data` graph they're stored as the graph's `edge_index`; on a
    `HeteroData` graph, as the edge type `(node_type, link_name, node_type)`.

    Args:
        source: The edges, or the context key holding them: a `[2, num_edges]`
            tensor, array or list of node indices, sources in the first row and
            destinations in the second.
        undirected: If True, adds the reverse of every edge. This also merges
            duplicate edges and sorts them. If False, the edges are used as given.
        node_type: Node type to connect.
        link_name: Relation name of the edge type, on `HeteroData` graphs.

    Raises:
        KeyError: If `source` is a key that isn't in the context.
        ValueError: If `node_type` isn't in the graph, or the edges don't have
            shape `[2, num_edges]` or refer to nodes that don't exist.
    """

    def __init__(self, source='edge_index', undirected=False, node_type='documents', link_name='similar'):
        self.source = source
        self.undirected = undirected
        self.node_type = node_type
        self.link_name = link_name

        self.str_parameters = {
            'source': source if isinstance(source, str) else type(source).__name__,
            'undirected': undirected,
            'node_type': node_type,
            'link_name': link_name
        }

    def run(self, context):
        data = context['graph']

        if self.node_type not in context['node_types']:
            raise ValueError(f'"{self.node_type}" not a valid type, only {context["node_types"]}')

        type_data = data[self.node_type] if isinstance(data, HeteroData) else data
        num_nodes = type_data.num_nodes

        edges = context[self.source] if isinstance(self.source, str) else self.source
        edge_index = torch.as_tensor(edges, dtype=torch.long)

        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(f'The edges must have shape [2, num_edges], got {list(edge_index.shape)}')

        if edge_index.numel() > 0 and (edge_index.min() < 0 or edge_index.max() >= num_nodes):
            raise ValueError(
                f'The edges refer to nodes {edge_index.min().item()} to {edge_index.max().item()}, '
                f'but there are only {num_nodes} "{self.node_type}" nodes'
            )

        if self.undirected:
            edge_index = to_undirected(edge_index, num_nodes=num_nodes)

        if isinstance(data, HeteroData):
            data[self.node_type, self.link_name, self.node_type].edge_index = edge_index
        else:
            data.edge_index = edge_index

        return context
