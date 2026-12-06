from collections import defaultdict


def reciprocal_rank_fusion(
    result_sets,
    k=60,
    top_n=10,
):
    scores = defaultdict(float)
    documents = {}

    for result_set in result_sets:

        for rank, document in enumerate(
            result_set["documents"],
            start=1,
        ):
            metadata = document.get("metadata", {})

            document_id = metadata.get("document_id")
            version = metadata.get("document_version")
            chunk_index = metadata.get("chunk_index")

            # Stable identity for deduplication.
            key = (
                f"{document_id}:{version}:{chunk_index}"
                if document_id is not None
                else document["content"]
            )

            scores[key] += 1.0 / (k + rank)
            documents[key] = document

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        {
            **documents[doc_id],
            "rrf_score": score,
        }
        for doc_id, score in ranked[:top_n]
    ]