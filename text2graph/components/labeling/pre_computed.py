from ..component import Component
from ..component_registry import register_component

import torch

from torch_geometric.data import HeteroData


@register_component('pre_computed_labels')
class PreComputedLabels(Component):
    """Labels the sampled nodes with pre-computed labels.

    Only the sampled nodes' labels change; other nodes keep theirs. So do 
    sampled nodes without a pre-computed label (-1). Each node labeled here 
    gets a `label_info` entry `{'source': label_source_name, 'prob': confidence}`, 
    plus `extra_label_info`.

    Args:
        source: The labels, or the context key holding them: a tensor, array or list
            with one class id per node, in the graph's node order; -1 marks nodes
            without a label.
        confidences: Optional confidence of each label, or the context key holding
            them: a tensor, array or list with one number per node. Stored as given
            in `label_info`, where other labelers use a 0 to 1 scale. Defaults to
            1.0 for every label.
        mask_name: Context key of the boolean mask of nodes to label, e.g. set by a
            sampler. `None` labels every node.
        node_type: Node type to label.
        label_attribute: Node attribute the labels are written to (created, all
            -1, if missing).
        label_source_name: The `source` in each `label_info` entry, e.g. the name of
            the model the labels came from.
        extra_label_info: Optional extra fields for the `label_info` entries: a dict
            added to all of them, or a list with one dict per node, in the graph's
            node order. Can't replace `source` and `prob`.

    Raises:
        KeyError: If `source`, `confidences` or `mask_name` is a key that isn't in
            the context.
        ValueError: If `node_type` isn't in the graph, or the labels, confidences or
            list of extra fields don't have one entry per node.
    """

    def __init__(
        self,
        source,
        confidences=None,
        mask_name='to_label',
        node_type='documents',
        label_attribute='pseudo_y',
        label_source_name='pre_computed_labels',
        extra_label_info=None
    ):
        self.source = source
        self.confidences = confidences
        self.mask_name = mask_name
        self.node_type = node_type
        self.label_attribute = label_attribute
        self.label_source_name = label_source_name
        self.extra_label_info = extra_label_info

        self.str_parameters = {
            'source': source if isinstance(source, str) else type(source).__name__,
            'mask_name': mask_name,
            'node_type': node_type,
            'label_attribute': label_attribute,
            'label_source_name': label_source_name
        }

        if confidences is not None:
            self.str_parameters |= {
                'confidences': confidences if isinstance(confidences, str) else type(confidences).__name__
            }

    @staticmethod
    def _get_node_values(context, source, name, dtype, num_nodes):
        values = context[source] if isinstance(source, str) else source
        values = torch.as_tensor(values).to(dtype).cpu()

        if values.shape != (num_nodes,):
            raise ValueError(f'The {name} must have shape [{num_nodes}], one per node, got {list(values.shape)}')

        return values

    def run(self, context):
        data = context['graph']

        if self.node_type not in context['node_types']:
            raise ValueError(f'"{self.node_type}" not a valid type, only {context["node_types"]}')

        type_data = data[self.node_type] if isinstance(data, HeteroData) else data
        num_nodes = type_data.num_nodes

        labels = self._get_node_values(context, self.source, 'labels', torch.long, num_nodes)

        if self.confidences is None:
            confidences = torch.ones(num_nodes)
        else:
            confidences = self._get_node_values(context, self.confidences, 'confidences', torch.float, num_nodes)

        extra = self.extra_label_info or {}
        if not isinstance(extra, dict) and len(extra) != num_nodes:
            raise ValueError(f'extra_label_info must have one dict per node ({num_nodes}), got {len(extra)}')

        label_mask = labels != -1
        if self.mask_name is not None:
            label_mask &= context[self.mask_name].cpu()

        if type_data.get(self.label_attribute) is None:
            type_data[self.label_attribute] = torch.full((num_nodes,), -1)

        type_data[self.label_attribute][label_mask] = labels[label_mask]

        if not context.get('label_info'):
            context['label_info'] = [{} for _ in range(num_nodes)]

        for node_id in torch.nonzero(label_mask).flatten().tolist():
            context['label_info'][node_id] = {
                **(extra if isinstance(extra, dict) else extra[node_id]),
                'source': self.label_source_name,
                'prob': confidences[node_id].item()
            }

        return context
