
import math


def relevant_ids(results, relevant_start_indices):
    relevant = set(relevant_start_indices)

    return [
        item["metadata"].get("start_index")
        for item in results
        if item["metadata"].get("start_index") in relevant
    ]


def recall_at_k(results, relevant_ids_set, k):

    if not relevant_ids_set:
        return None

    retrieved = {
        item["metadata"].get("start_index")
        for item in results[:k]
    }

    return len(retrieved & relevant_ids_set) / len(relevant_ids_set)


def precision_at_k(results, relevant_ids_set, k):

    if not results[:k]:
        return 0.0

    retrieved = {
        item["metadata"].get("start_index")
        for item in results[:k]
    }

    return (
        len(retrieved & relevant_ids_set)
        / min(k, len(results))
    )


def reciprocal_rank(results, relevant_ids_set):

    for rank, item in enumerate(results, start=1):

        if item["metadata"].get("start_index") in relevant_ids_set:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(results, relevant_ids_set, k):

    dcg = 0.0

    for rank, item in enumerate(results[:k], start=1):

        is_relevant = (
            item["metadata"].get("start_index")
            in relevant_ids_set
        )

        if is_relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_relevant = min(len(relevant_ids_set), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    return dcg / idcg if idcg else 0.0
