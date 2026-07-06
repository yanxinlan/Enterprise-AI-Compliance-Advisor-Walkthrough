import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from google import genai
from google.genai import types

class ComplianceVectorStore:
    def __init__(self, api_key: Optional[str] = None, use_local_fallback: bool = True):
        """
        Initializes the vector store.
        If api_key is not provided, the client will look for GEMINI_API_KEY env variable.
        If GEMINI_API_KEY is missing and use_local_fallback is True, it falls back to sentence-transformers.
        """
        self.use_local = False
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if api_key == "mock_key":
            api_key = None
        
        if not api_key:
            if use_local_fallback:
                print("GEMINI_API_KEY not found. Falling back to local SentenceTransformers (all-MiniLM-L6-v2)...")
                from sentence_transformers import SentenceTransformer
                self.local_model = SentenceTransformer("all-MiniLM-L6-v2")
                self.use_local = True
            else:
                raise ValueError("No API key was provided and use_local_fallback is False.")
        else:
            self.client = genai.Client(api_key=api_key)
            
        self.model_name = "text-embedding-004"
        self.documents: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.doc_map: Dict[str, Dict[str, Any]] = {}

    def _get_embedding(self, text: str) -> List[float]:
        """
        Generates embedding for a single text block.
        """
        if self.use_local:
            return self.local_model.encode(text).tolist()

        try:
            response = self.client.models.embed_content(
                model=self.model_name,
                contents=text
            )
            if isinstance(response.embeddings, list):
                return response.embeddings[0].values
            return response.embedding.values
        except Exception as e:
            print(f"Warning: Failed to compute embedding via API: {e}. Falling back to local SentenceTransformers.")
            from sentence_transformers import SentenceTransformer
            if not hasattr(self, "local_model"):
                self.local_model = SentenceTransformer("all-MiniLM-L6-v2")
            self.use_local = True
            return self.local_model.encode(text).tolist()

    def _get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings for a batch of text blocks.
        """
        if not texts:
            return []
        
        if self.use_local:
            return self.local_model.encode(texts).tolist()
        
        try:
            response = self.client.models.embed_content(
                model=self.model_name,
                contents=texts
            )
            return [emb.values for emb in response.embeddings]
        except Exception as e:
            print(f"Warning: Failed to compute batch embeddings via API: {e}. Falling back to local SentenceTransformers.")
            from sentence_transformers import SentenceTransformer
            if not hasattr(self, "local_model"):
                self.local_model = SentenceTransformer("all-MiniLM-L6-v2")
            self.use_local = True
            return self.local_model.encode(texts).tolist()

    def add_documents_from_jsonl(self, file_path: str, batch_size: int = 20, strict: bool = False) -> bool:
        """
        Reads chunked documents from a JSONL file.
        If pre-computed embeddings exist in the file, it loads them directly.
        Otherwise, it computes embeddings using the article_content field.
        Returns True if pre-computed embeddings were loaded, False otherwise.
        """
        if not file_path or not os.path.exists(file_path):
            raise FileNotFoundError(f"Provided file path '{file_path}' is empty or does not exist.")

        loaded_docs = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                loaded_docs.append(json.loads(line))

        if not loaded_docs:
            print("No documents found in the file.")
            return False

        # Check if ALL documents already contain embeddings
        has_precomputed = all("embedding" in doc and doc["embedding"] for doc in loaded_docs)

        if has_precomputed:
            print(f"Loading pre-computed embeddings directly from {file_path}...")
            embeddings_list = [doc["embedding"] for doc in loaded_docs]
            new_embeddings_arr = np.array(embeddings_list, dtype=np.float32)
        else:
            if strict:
                raise ValueError(f"Strict loading failed: file '{file_path}' does not contain pre-computed embeddings.")
            # Generate embeddings using only article_content
            texts_to_embed = [doc.get("article_content", "") for doc in loaded_docs]
            print(f"Generating embeddings for {len(loaded_docs)} documents using {self.model_name if not self.use_local else 'local model'}...")
            
            all_embeddings = []
            for i in range(0, len(texts_to_embed), batch_size):
                batch = texts_to_embed[i:i + batch_size]
                batch_embeddings = self._get_embeddings_batch(batch)
                all_embeddings.extend(batch_embeddings)

            # Store the embeddings inside each document dictionary for serialization
            for doc, emb in zip(loaded_docs, all_embeddings):
                doc["embedding"] = emb

            new_embeddings_arr = np.array(all_embeddings, dtype=np.float32)

        # Update store data structures
        if self.embeddings is None:
            self.embeddings = new_embeddings_arr
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings_arr])

        self.documents.extend(loaded_docs)
        
        # Build article map for cross-references O(1) lookup
        for doc in loaded_docs:
            art_id = doc.get("article_id")
            if art_id:
                self.doc_map[art_id] = doc

        print(f"Successfully loaded and indexed {len(loaded_docs)} documents.")
        return has_precomputed

    def save_to_jsonl(self, file_path: str):
        """
        Saves the documents and their pre-computed embeddings to a JSONL file.
        """
        # Ensure parent directory exists
        parent = os.path.dirname(file_path)
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)

        with open(file_path, "w", encoding="utf-8") as f:
            for doc in self.documents:
                # We save the doc dict which contains the "embedding" key
                f.write(json.dumps(doc) + "\n")
        print(f"Vector store saved locally to: {file_path}")

    def search(self, query: str, similarity_threshold: float = 0.5, top_k: Optional[int] = None, filter_regulation: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Searches the vector store.
        Checks compliance_triggers keyword match first, then filters rest by similarity_threshold.
        Resolves related cross-references automatically.
        """
        if not self.documents or self.embeddings is None:
            print("Vector store is empty.")
            return []

        query_lower = query.lower()
        
        # Calculate semantic similarities
        query_emb = np.array(self._get_embedding(query), dtype=np.float32)
        norm_query = query_emb / np.linalg.norm(query_emb)
        norm_docs = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        similarities = np.dot(norm_docs, norm_query)

        scored_docs = []
        for idx, doc in enumerate(self.documents):
            if filter_regulation and doc.get("source_regulation") != filter_regulation:
                continue

            # 1. Check direct keyword triggers
            triggered = False
            triggers = doc.get("compliance_triggers") or []
            for trigger in triggers:
                if trigger and trigger.lower() in query_lower:
                    triggered = True
                    break

            similarity_score = float(similarities[idx])

            # Triggered documents are directly included and boosted.
            # Non-triggered documents are filtered by similarity_threshold.
            if triggered:
                score = similarity_score + 2.0
                scored_docs.append((score, doc))
            elif similarity_score >= similarity_threshold:
                score = similarity_score
                scored_docs.append((score, doc))

        # Rank all matching documents by their combined score
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        # Apply top_k limit if specified
        if top_k is not None:
            scored_docs = scored_docs[:top_k]

        results = []
        for score, doc in scored_docs:
            # 2. Resolve cross-references
            resolved_refs = []
            cross_refs = doc.get("cross_references") or []
            embedded_refs = doc.get("embedded_cross_reference_content") or {}

            for ref in cross_refs:
                ref_id = ref.get("article_id") if isinstance(ref, dict) else ref
                if not ref_id:
                    continue
                
                # Try finding from the loaded doc_map first
                if ref_id in self.doc_map:
                    ref_doc = self.doc_map[ref_id]
                    resolved_refs.append({
                        "article_id": ref_doc.get("article_id"),
                        "article_title": ref_doc.get("article_title"),
                        "article_content": ref_doc.get("article_content"),
                        "risk_indicators": ref_doc.get("risk_indicators")
                    })
                # Fallback to embedded_cross_reference_content if available
                elif ref_id in embedded_refs:
                    resolved_refs.append({
                        "article_id": ref_id,
                        "article_title": "",
                        "article_content": embedded_refs[ref_id],
                        "risk_indicators": {}
                    })

            results.append({
                "score": score,
                "article_id": doc.get("article_id"),
                "article_title": doc.get("article_title"),
                "article_content": doc.get("article_content"),
                "risk_indicators": doc.get("risk_indicators"),
                "compliance_triggers": doc.get("compliance_triggers"),
                "cross_references": doc.get("cross_references"),
                "resolved_cross_references": resolved_refs
            })

        return results
