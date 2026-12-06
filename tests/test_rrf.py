from app.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_combines_rankings():

    results = [
        {
            "query": "query one",
            "documents": [
                {
                    "content": "Chunk A",
                    "metadata": {"chunk_index": 0},
                },
                {
                    "content": "Chunk B",
                    "metadata": {"chunk_index": 1},
                },
            ],
        },
        {
            "query": "query two",
            "documents": [
                {
                    "content": "Chunk B",
                    "metadata": {"chunk_index": 1},
                },
                {
                    "content": "Chunk A",
                    "metadata": {"chunk_index": 0},
                },
            ],
        },
    ]

    fused = reciprocal_rank_fusion(
        results,
        k=60,
        top_n=2,
    )

    assert len(fused) == 2
    assert fused[0]["rrf_score"] > 0
    assert fused[0]["rrf_score"] == fused[1]["rrf_score"]