"""Components that give nodes their features.

- `SentenceEmbeddingExtractor` (`sentence_embedding_extractor`): embeds each
  node's text with a sentence-transformers model.
- `PreComputedFeatures` (`pre_computed_features`): features that already exist,
  e.g. the ones that come with a dataset.
"""

from .sentence_embedding import SentenceEmbeddingExtractor
from .pre_computed import PreComputedFeatures

__all__ = [
    'SentenceEmbeddingExtractor',
    'PreComputedFeatures',
]
