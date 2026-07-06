import os
from vector_store import ComplianceVectorStore

class AIActVectorStore(ComplianceVectorStore):
    def __init__(self, api_key: str = None, use_local_fallback: bool = True):
        super().__init__(api_key=api_key, use_local_fallback=use_local_fallback)
        self.default_source = "rag/ai_act_chunks.jsonl"
        self.default_serialized = "rag/ai_act_vector_store.jsonl"

    def load(self, strict: bool = False):
        """
        Loads EU AI Act articles. Checks for serialized target first.
        If strict is True, it will raise an error if serialized file is missing or incomplete,
        guaranteeing no embedding generation.
        """
        # Resolve correct serialized path using the absolute directory of __file__
        parent_dir = os.path.dirname(os.path.abspath(__file__))
        serialized_path = os.path.join(parent_dir, os.path.basename(self.default_serialized))
        
        # Fallback to default if not found
        if not os.path.exists(serialized_path):
            serialized_path = self.default_serialized

        if strict:
            if not os.path.exists(serialized_path):
                raise FileNotFoundError(f"Strict load failed: EU AI Act serialized file '{serialized_path}' does not exist.")
            self.add_documents_from_jsonl(serialized_path, strict=True)
            return

        if os.path.exists(serialized_path):
            print(f"Loading serialized EU AI Act vector store from {serialized_path}...")
            loaded_precomputed = self.add_documents_from_jsonl(serialized_path)
            if not loaded_precomputed:
                print("Pre-computed EU AI Act embeddings not found in serialized file. Generating and saving...")
                self.save_to_jsonl(serialized_path)
        else:
            print(f"EU AI Act serialized file not found. Building from source chunks: {self.default_source}...")
            parent_dir = os.path.dirname(os.path.abspath(__file__))
            source_path = os.path.join(parent_dir, os.path.basename(self.default_source))
            if not os.path.exists(source_path):
                source_path = self.default_source

            self.add_documents_from_jsonl(source_path)
            self.save_to_jsonl(serialized_path)
