import re
from datetime import date
from uuid import uuid4

import numpy as np

from crag import ContradictionRAG, Passage
from memory.vector_db import ChromaRetriever, chroma_client


class FakeEmbeddingModel:
    vocabulary = {
        "refund": 0,
        "request": 1,
        "requests": 1,
        "available": 2,
        "within": 3,
        "day": 4,
        "days": 4,
        "purchase": 5,
        "14": 6,
        "30": 7,
    }

    def __init__(self):
        self.encoded = []

    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            texts = [texts]
        self.encoded.extend(texts)
        vectors = np.zeros((len(texts), 8), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z]+|\d+", text.lower()):
                index = self.vocabulary.get(token)
                if index is not None:
                    vectors[row, index] += 1
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = np.divide(vectors, norms, out=vectors, where=norms != 0)
        return vectors


def test_chroma_retrieval_finds_rag_contradictions_and_reuses_embeddings():
    unique = uuid4().hex[:8]
    passages = [
        Passage(0, "policy_old", "Old policy", "archive", date(2024, 1, 1),
                0.5, f"Refund requests are available within 14 days of purchase {unique}."),
        Passage(1, "policy_new", "New policy", "official", date(2025, 1, 1),
                0.9, f"Refund requests are available within 30 days of purchase {unique}."),
    ]
    model = FakeEmbeddingModel()
    retriever = None
    try:
        retriever = ChromaRetriever(
            passages,
            embedding_model=model,
            client=chroma_client,
        )
        result = ContradictionRAG(passages, retriever=retriever).ask(
            "How many days are refund requests available?"
        )

        assert len(result.disputes) == 1
        assert result.disputes[0].top.doc_id == "policy_new"
        assert [p.doc_id for p, _ in result.disputes[0].dissent] == ["policy_old"]

        previous_encoding_count = len(model.encoded)
        ChromaRetriever(
            passages,
            embedding_model=model,
            client=retriever.client,
        )
        assert len(model.encoded) == previous_encoding_count
    finally:
        if retriever is not None:
            chroma_client.delete_collection(retriever.collection.name)


if __name__ == "__main__":
    test_chroma_retrieval_finds_rag_contradictions_and_reuses_embeddings()
    print("ok   test_chroma_retrieval_finds_rag_contradictions_and_reuses_embeddings")
