"""Reciprocal rank fusion: reward documents that rank well in either list."""


def fuse(*rankings, k=60):
    """Each list adds 1 / (k + rank), rank starting at 1. Absent documents add nothing.

    Exact ties go to the smaller document, which is the smaller ID because rows are in ID order.
    """
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))
