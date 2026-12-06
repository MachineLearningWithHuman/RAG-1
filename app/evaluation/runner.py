
class RAGEvaluationRunner:

    def __init__(self, rag_service):
        self.rag_service = rag_service

    def run_sample(self, sample):

        response = self.rag_service.answer(
            question=sample["question"]
        )

        answer = response["answer"]

        contexts = [
            source["content"]
            for source in response["sources"]
            if source.get("content")
        ]

        return {
            "user_input": sample["question"],
            "response": answer,
            "retrieved_contexts": contexts,
            "reference": sample["ground_truth"],
            "reference_contexts": sample[
                "reference_contexts"
            ],
        }
