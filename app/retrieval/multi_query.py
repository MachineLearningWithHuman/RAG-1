from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.core.config import settings


class MultiQueryGenerator:

    def __init__(self, num_queries=3):
        self.num_queries = num_queries

        self.llm = ChatOllama(
            model=settings.LLM_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
            # ChatOllama has no `timeout` field (it is silently ignored);
            # the timeout must reach the underlying HTTP client.
            client_kwargs={
                "timeout": float(settings.OLLAMA_TIMEOUT_SECONDS),
            },
        )

        self.prompt = ChatPromptTemplate.from_template("""
You are an expert search query generator.

Generate {num_queries} different search queries
for the user's question.

Rules:
- Preserve the original intent.
- Explore different relevant terminology.
- Avoid redundant queries.
- Do not answer the question.
- Return one query per line.
- Do not include numbering or explanations.

Question:
{question}
""")

        self.chain = self.prompt | self.llm

    def generate(self, question: str):

        response = self.chain.invoke({
            "question": question,
            "num_queries": self.num_queries,
        })

        queries = [
            line.strip("- ").strip()
            for line in response.content.splitlines()
            if line.strip()
        ]

        queries = list(dict.fromkeys(queries))

        return [question] + queries[:self.num_queries]