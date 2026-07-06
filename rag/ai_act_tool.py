import os
import sys
import json
from typing import List, Dict, Any

# Ensure correct sys.path so we can import local vector store modules
sys.path.append(os.path.dirname(__file__))

from ai_act_vector_store import AIActVectorStore

def retrieve_ai_act_compliance_context(queries: List[str], threshold: float = 0.55, output_file: str = "rag/retrieved_ai_act_articles.jsonl") -> List[Dict[str, Any]]:
    """
    RAG Tool to retrieve relevant EU AI Act articles based on user/LLM input queries.
    Strictly loads pre-computed vector store (no embedding computation at query time).
    Deduplicates results and stores them in an EU AI Act JSONL file, returning the result list.
    
    Args:
        queries (List[str]): List of query strings passed by the agent/LLM.
        threshold (float): Similarity threshold (default 0.55).
        output_file (str): File path to save retrieved EU AI Act JSONL results.
        
    Returns:
        List[Dict[str, Any]]: List of retrieved EU AI Act articles with all metadata and resolved cross-references.
    """
    if not queries:
        return []

    # 1. Load EU AI Act vector store strictly from serialized file
    ai_act_store = AIActVectorStore()
    ai_act_store.load(strict=True)

    # Dictionary to deduplicate by article_id
    unique_articles: Dict[str, Dict[str, Any]] = {}

    # 2. Perform retrieval for each query
    for query in queries:
        ai_act_results = ai_act_store.search(query, similarity_threshold=threshold)

        for result in ai_act_results:
            article_id = result.get("article_id")
            source_reg = "EU AI Act"

            title = result.get("article_title") or ""
            content = result.get("article_content") or ""
            cross_refs = result.get("cross_references") or []
            embedded_cross_refs = result.get("embedded_cross_reference_content") or {}
            risk_ind = result.get("risk_indicators") or {}
            resolved_refs = result.get("resolved_cross_references") or []

            if article_id not in unique_articles:
                unique_articles[article_id] = {
                    "article_id": article_id,
                    "article_title": title,
                    "source_regulation": source_reg,
                    "article_content": content,
                    "cross_reference": cross_refs,
                    "cross_references": cross_refs,
                    "embedded_cross_reference_content": embedded_cross_refs,
                    "risk_indicator": risk_ind,
                    "risk_indicators": risk_ind,
                    "resolved_cross_references": resolved_refs
                }

    results_list = list(unique_articles.values())

    # 3. Write concatenated distinct results to output JSONL
    if output_file:
        parent_dir = os.path.dirname(output_file)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)

        with open(output_file, "w", encoding="utf-8") as f:
            for article in results_list:
                f.write(json.dumps(article) + "\n")

    return results_list
