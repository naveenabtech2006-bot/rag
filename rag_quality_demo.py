# rag_quality_engine_demo.py

from typing import List
import numpy as np

# -----------------------------
# Sample Knowledge Base
# -----------------------------
documents = [
    "RAG stands for Retrieval Augmented Generation.",
    "It combines retrieval with language models.",
    "Quality of knowledge base affects output accuracy.",
    "Python is a programming language.",
]

# -----------------------------
# Simple Query
# -----------------------------
query = "What is powerbi?"

# -----------------------------
# Step 1: Simple Retrieval (Keyword Match)
# -----------------------------
def retrieve_docs(query: str, docs: List[str], top_k: int = 2):
    scores = []
    for doc in docs:
        score = sum(1 for word in query.lower().split() if word in doc.lower())
        scores.append(score)

    # Get top-k docs
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [docs[i] for i in top_indices], [scores[i] for i in top_indices]

# -----------------------------
# Step 2: Quality Evaluation
# -----------------------------
def evaluate_quality(retrieved_docs: List[str], scores: List[int]):
    relevance_score = np.mean(scores)

    # Diversity check (unique docs)
    diversity_score = len(set(retrieved_docs)) / len(retrieved_docs)

    # Final Quality Score
    quality_score = (relevance_score * 0.7) + (diversity_score * 0.3)

    return {
        "relevance_score": relevance_score,
        "diversity_score": diversity_score,
        "quality_score": quality_score
    }

# -----------------------------
# Step 3: Run Pipeline
# -----------------------------
retrieved_docs, scores = retrieve_docs(query, documents)

print("\n🔍 Retrieved Documents:")
for doc in retrieved_docs:
    print("-", doc)

quality = evaluate_quality(retrieved_docs, scores)

print("\n📊 Quality Metrics:")
print("Relevance Score:", quality["relevance_score"])
print("Diversity Score:", quality["diversity_score"])
print("Final Quality Score:", quality["quality_score"])

# -----------------------------
# Step 4: Simple Answer Generation
# -----------------------------
def generate_answer(docs: List[str]):
    return " ".join(docs)

answer = generate_answer(retrieved_docs)

print("\n💡 Generated Answer:")
print(answer)