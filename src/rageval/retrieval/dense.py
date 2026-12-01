from collections.abc import Iterator

import numpy as np


def rank_document_rows(
    query_vectors: np.ndarray, document_vectors: np.ndarray
) -> Iterator[np.ndarray]:
    """Yield document row numbers in descending score order for each query."""
    if not np.isfinite(query_vectors).all():
        raise ValueError("Non-finite query embeddings.")

    scores = query_vectors @ document_vectors.T
    for row_scores in scores:
        yield np.argsort(-row_scores, kind="stable")