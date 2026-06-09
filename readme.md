"""# Enterprise Two-Stage RAG Pipeline: System Prompt & Build Guide

## Overview
This file contains the architecture specifications and master system prompts required to build a highly optimized, enterprise-grade Two-Stage Retrieval-Augmented Generation (RAG) pipeline. The system is designed to maximize **Recall** in Stage 1 and ruthlessly optimize for **Precision** in Stage 2 using statistical anomaly detection.

---

## Architecture Specifications

### 1. Ingestion & Storage Layer
* **Chunking Strategy:** Fixed-size chunks of 1,200 characters.
* **Vector Database:** ChromaDB.
* **Metadata:** Each vector must be securely paired with its raw text and source document name in the metadata fields.
* **Embedding Model:** Standard dense embedding model (e.g., `text-embedding-3-small` or `bge-large-en`).

### 2. Stage 1: The High-Recall Wide Net
* **Query Transformation:** Implement HyDE (Hypothetical Document Embeddings) to generate a synthetic ideal answer before querying.
* **Search Metric:** Cosine Similarity.
* **Quality Floor:** Intentionally loose `> 0.55` Cosine Similarity to capture creative or indirect phrasing.
* **Quantity Guardrail:** Hard cap at `top_k=150` candidates to protect memory and downstream processing speed.

### 3. Stage 2: The High-Precision Statistical Filter
* **Model:** Cross-Encoder running via ONNX Runtime.
* **Optimization:** FP16 (Half-Precision) batch processing for simultaneous scoring.
* **Statistical Analysis:** Calculate Mean ($\mu$) and Standard Deviation ($\sigma$) of the 150 candidate scores.
* **Gatekeeper Logic:** A chunk is kept ONLY if: `(Z-score >= 1.5) OR (Raw Score >= 0.80)`
* **Final Output:** A refined list of 10 to 15 ultra-high-fidelity contexts.

---

## Master AI Implementation Prompt

*Copy and paste the prompt below into your AI coding assistant (e.g., Cursor, GitHub Copilot, or ChatGPT) to generate the complete Python implementation.*

Code output
README.md generated successfully

```text
Act as a Senior AI/ML Engineer specializing in Search and Retrieval-Augmented Generation (RAG) systems. 

I need you to write the complete, production-ready Python code for a Two-Stage Retrieval Pipeline. Use `chromadb` for vector storage, `onnxruntime` for the reranker, and `numpy`/`scipy` for statistical calculations.

Please structure the code into three main classes/modules:

1. DataIngestion:
- A function that takes raw text, chunks it into 1,200-character blocks (with a slight overlap of 100 chars).
- Embeds the chunks using a standard sentence-transformer model.
- Upserts the vectors into ChromaDB, ensuring the raw chunk text and a 'source_document' string are saved in the metadata.

2. StageOneRetriever:
- Implements a HyDE (Hypothetical Document Embeddings) step. Mock the LLM call for now, but show where the synthetic answer is generated.
- Embeds the synthetic answer.
- Queries ChromaDB using Cosine Similarity.
- Applies a hard filter to drop anything below a 0.55 similarity score.
- Applies a hard guardrail to return a maximum of 150 candidate chunks.

3. StageTwoStatisticalReranker:
- Loads a cross-encoder model using ONNX runtime optimized for FP16 (assume the ONNX model path is provided).
- Takes the user's original query and the 150 candidates from Stage 1, and processes them in a single batch matrix pass.
- Extracts the scores and calculates the Mean and Standard Deviation for the batch using `numpy`.
- Calculates the Z-score for each chunk's cross-encoder score.
- Implements the hybrid gatekeeper rule: ONLY keep chunks where `Z-score >= 1.5` OR `Rerank Score >= 0.80`.
- Returns the final sorted list of high-fidelity chunks (expected 10-15 results).

Requirements:
- Add detailed docstrings and inline comments explaining the statistical math (Z-score) and the FP16 batching logic.
- Ensure efficient memory management for the ONNX inference.
- Include a main execution block (`if __name__ == "__main__":`) that mocks a user query and run