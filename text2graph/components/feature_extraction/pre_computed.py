from ..component import Component
from ..component_registry import register_component

import torch
import torch.nn.functional as F

from torch_geometric.data import HeteroData


@register_component('pre_computed_features')
class PreComputedFeatures(Component):
    """Gives nodes pre-computed features. They replace any existing features 
    in the same attribute.

    They're stored as `graph_embedding_attribute` on the nodes of `node_type`, as a
    float tensor on the CPU.

    Args:
        source: The features, or the context key holding them: a
            `[num_nodes, num_features]` tensor, array or list, with one row per node
            in the graph's node order.
        normalize: If True, L2-normalizes each node's features, so dot products
            between them are cosine similarities (`KNNEdgeCreator` compares nodes by
            dot product). If False, the features are used as given.
        node_type: Node type the features belong to.
        graph_embedding_attribute: Node attribute the features are stored in.

    Raises:
        KeyError: If `source` is a key that isn't in the context.
        ValueError: If `node_type` isn't in the graph, or the features don't have
            shape `[num_nodes, num_features]`.
    """

    def __init__(self, source='features', normalize=False, node_type='documents', graph_embedding_attribute='x'):
        self.source = source
        self.normalize = normalize
        self.node_type = node_type
        self.graph_embedding_attribute = graph_embedding_attribute

        self.str_parameters = {
            'source': source if isinstance(source, str) else type(source).__name__,
            'normalize': normalize,
            'node_type': node_type,
            'graph_embedding_attribute': graph_embedding_attribute
        }

    def run(self, context):
        data = context['graph']

        if self.node_type not in context['node_types']:
            raise ValueError(f'"{self.node_type}" not a valid type, only {context["node_types"]}')

        type_data = data[self.node_type] if isinstance(data, HeteroData) else data
        num_nodes = type_data.num_nodes

        features = context[self.source] if isinstance(self.source, str) else self.source
        features = torch.as_tensor(features).to(torch.float).cpu()

        if features.dim() != 2 or features.size(0) != num_nodes:
            raise ValueError(
                f'The features must have shape [{num_nodes}, num_features], one row per "{self.node_type}" node, '
                f'got {list(features.shape)}'
            )

        if self.normalize:
            features = F.normalize(features, p=2, dim=-1)

        type_data[self.graph_embedding_attribute] = features

        return context
