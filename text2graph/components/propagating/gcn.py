from ..component_registry import register_component
from ...gnn import GCN
from .base import HomogeneousPropagator


@register_component('gcn_propagator')
class GCNPropagator(HomogeneousPropagator):
    """Propagates labels with a GCN trained on the labeled nodes of `node_type`.

    Args:
        dropout: Dropout probability while training, applied after the ReLU of each
            hidden layer; 0 disables it.
        **kwargs: See `HomogeneousPropagator` and `GNNPropagator`.
    """

    source = 'gcn_propagator'

    def __init__(self, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.dropout = dropout
        self.str_parameters['dropout'] = dropout

    def _build_model(self, data, num_classes):
        return GCN(
            in_channels=data[self.graph_embedding_attribute].shape[1],
            hidden_channels=self.hidden_channels,
            out_channels=num_classes,
            num_layers=self.num_layers,
            dropout=self.dropout
        )

    def _forward(self, model, data):
        return model(data[self.graph_embedding_attribute], data.edge_index)
