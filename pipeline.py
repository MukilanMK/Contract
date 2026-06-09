import os
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForSequenceClassification
import scipy.stats as stats

class DataIngestion:
    def __init__(self, chroma_client: chromadb.ClientAPI, collection_name: str = "rag_collection"):
        """
        Initializes DataIngestion with ChromaDB client and SentenceTransformer model.
        """
        self.chroma_client = chroma_client
        # Ensure cosine similarity is used for the collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chunk_size = 1200
        self.chunk_overlap = 100

    def chunk_text(self, text: str) -> list[str]:
        """
        Chunks text into 1,200-character blocks with 100-character overlap.
        """
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def ingest(self, raw_text: str, source_document: str):
        """
        Chunks text, embeds it, and upserts into ChromaDB.
        """
        chunks = self.chunk_text(raw_text)
        if not chunks:
            return

        embeddings = self.embedding_model.encode(chunks).tolist()
        
        ids = [f"{source_document}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source_document": source_document, "text": chunk} for chunk in chunks]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=chunks # Also storing as documents for convenience
        )
        print(f"Ingested {len(chunks)} chunks from {source_document}.")


class StageOneRetriever:
    def __init__(self, chroma_client: chromadb.ClientAPI, collection_name: str = "rag_collection"):
        self.chroma_client = chroma_client
        self.collection = self.chroma_client.get_collection(name=collection_name)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    def retrieve(self, risk_statement: str) -> list[dict]:
        """
        Retrieves top 150 candidates using the provided risk statement and Cosine Similarity, filtering scores >= 0.55.
        Note: ChromaDB's cosine distance is 1 - cosine similarity. 
        So distance <= 0.45 means similarity >= 0.55.
        """
        query_embedding = self.embedding_model.encode([risk_statement]).tolist()

        # Hard guardrail: top_k = 150
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=150,
            include=['documents', 'metadatas', 'distances']
        )

        candidates = []
        if results['distances'] and results['distances'][0]:
            for doc, meta, distance in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
                similarity = 1.0 - distance # Convert cosine distance back to similarity
                # Quality Floor: > 0.55 similarity
                if similarity > 0.55:
                    candidates.append({
                        "text": doc,
                        "metadata": meta,
                        "similarity": similarity
                    })
        
        print(f"Stage 1 Retrieved {len(candidates)} candidates (after similarity filter).")
        return candidates


class StageTwoStatisticalReranker:
    def __init__(self, model_path: str):
        """
        Loads the cross-encoder ONNX model.
        """
        # We specify the provider to be CPUExecutionProvider or CUDAExecutionProvider
        print(f"Loading ONNX model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # Assuming the model is optimized and exported with FP16 if needed.
        self.model = ORTModelForSequenceClassification.from_pretrained(model_path)

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        """
        Processes candidates in a single batch matrix pass, computes Z-scores,
        and applies the hybrid gatekeeper rule.
        """
        if not candidates:
            return []

        # Prepare batch inputs: pairs of (query, document)
        pairs = [[query, cand["text"]] for cand in candidates]
        
        print(f"Stage 2 Processing batch of size {len(pairs)}...")
        inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors="pt")
        
        # Single batch matrix pass
        outputs = self.model(**inputs)
        # For sequence classification models acting as cross-encoders, we typically take logits.
        # If the model has 1 label, logits shape is (batch, 1).
        logits = outputs.logits.detach().numpy().flatten()
        
        # Cross-encoder outputs can be raw logits; depending on the model, we might apply sigmoid.
        # ms-marco-MiniLM-L-6-v2 outputs logits where higher is better. 
        # To get a "score" roughly between 0 and 1, we can use sigmoid, or just use logits directly for Z-score.
        # The prompt asks for `Rerank Score >= 0.80`, implying a normalized score (like probability).
        # We'll apply sigmoid to get a 0-1 range.
        import scipy.special
        scores = scipy.special.expit(logits)

        # Statistical Math (Z-score calculation)
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        print(f"Batch Statistics -> Mean: {mean_score:.4f}, Std Dev: {std_score:.4f}")

        # Handle edge case where std_dev is 0 to avoid division by zero
        if std_score > 0:
            z_scores = (scores - mean_score) / std_score
        else:
            z_scores = np.zeros_like(scores)

        # Apply hybrid gatekeeper rule
        final_candidates = []
        for i, cand in enumerate(candidates):
            score = scores[i]
            z_score = z_scores[i]
            
            # Hybrid Gatekeeper Rule: Z-score >= 1.5 OR Rerank Score >= 0.80
            if z_score >= 1.5 or score >= 0.80:
                cand["rerank_score"] = float(score)
                cand["z_score"] = float(z_score)
                final_candidates.append(cand)

        # Sort descending by rerank score
        final_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        print(f"Stage 2 Retained {len(final_candidates)} ultra-high-fidelity contexts.")
        return final_candidates

if __name__ == "__main__":
    # --- Main Execution Block ---
    
    # 1. Initialize ChromaDB Client
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # 2. Ingest Mock Data
    ingestion = DataIngestion(client)
    
    # Allow the user to provide documents for ingestion
    print("\n--- Document Ingestion ---")
    while True:
        add_more = input("Do you want to add a document? (y/n): ").strip().lower()
        if add_more != 'y':
            break
        
        source_type = input("Enter 'f' to provide a file path, or 't' to type text directly: ").strip().lower()
        if source_type == 'f':
            doc_path = input("Enter the path to the text file: ").strip()
            if os.path.exists(doc_path):
                with open(doc_path, 'r', encoding='utf-8') as f:
                    doc_text = f.read()
                doc_name = os.path.basename(doc_path)
                ingestion.ingest(doc_text, doc_name)
            else:
                print(f"File not found: {doc_path}")
        else:
            doc_text = input("Enter the text to ingest: ")
            doc_name = input("Enter a name for this document: ")
            if not doc_name.strip():
                doc_name = "user_provided_document"
            ingestion.ingest(doc_text, doc_name)

    # 3. Get list of risk statements
    print("\n--- Risk Identification ---")
    print("Enter the risk statements (ideal risky clauses) you want to search for.")
    risk_statements = []
    while True:
        risk = input("Enter a risk statement (or 'DONE' to finish): ").strip()
        if risk.upper() == 'DONE':
            break
        if risk:
            risk_statements.append(risk)
            
    if not risk_statements:
        print("No risk statements provided. Exiting.")
        exit(0)

    # 4 & 5. Retrieve and Rerank for each risk statement
    retriever = StageOneRetriever(client)
    onnx_model_path = "./onnx_cross_encoder"
    
    if not os.path.exists(onnx_model_path):
        print(f"\n[WARNING] ONNX model not found at {onnx_model_path}. Please run `python export_onnx.py` first.")
    else:
        reranker = StageTwoStatisticalReranker(onnx_model_path)
        
        for risk in risk_statements:
            print(f"\n==================================================")
            print(f"Analyzing Contract for Risk: {risk}")
            print(f"==================================================")
            
            candidates = retriever.retrieve(risk)
            final_results = reranker.rerank(risk, candidates)
            
            print(f"\n--- Potential Risk Clauses Found ---")
            if not final_results:
                print("No matching risk clauses found for this statement.")
            else:
                for i, res in enumerate(final_results):
                    print(f"Rank {i+1} | Score: {res['rerank_score']:.4f} | Z-Score: {res['z_score']:.4f} | Doc: {res['metadata']['source_document']}")
                    print(f"Clause Text: {res['text']}\n")
