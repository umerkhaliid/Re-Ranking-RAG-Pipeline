from sentence_transformers import CrossEncoder
import numpy as np
from typing import List, Tuple
import torch

class CrossEncoderReranker:
    def __init__(self, model_name='cross-encoder/ms-marco-MiniLM-L-6-v2'):
        """
        Initialize cross-encoder re-ranker
        
        Args:
            model_name: HuggingFace cross-encoder model
        """
        print(f"Loading cross-encoder model: {model_name}")
        self.model = CrossEncoder(model_name)
        
    def rerank(self, query: str, documents: List[str], top_k: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Re-rank documents using cross-encoder
        
        Args:
            query: Query text
            documents: List of document texts
            top_k: Number of top documents to return
            
        Returns:
            Tuple of (scores, indices) for top-k documents
        """
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]
        
        # Get relevance scores
        scores = self.model.predict(pairs)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        top_scores = scores[top_indices]
        
        return top_scores, top_indices
    
    def rerank_batch(self, queries: List[str], documents_list: List[List[str]], 
                     top_k: int = 3) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Re-rank multiple queries in batch
        
        Args:
            queries: List of queries
            documents_list: List of document lists (one per query)
            top_k: Number of top documents to return per query
            
        Returns:
            List of (scores, indices) tuples
        """
        results = []
        for query, documents in zip(queries, documents_list):
            scores, indices = self.rerank(query, documents, top_k)
            results.append((scores, indices))
        return results

class HybridRetriever:
    """
    Combines FAISS retrieval with cross-encoder re-ranking
    """
    def __init__(self, faiss_indexer, reranker, 
                 initial_k=50, final_k=3):
        """
        Args:
            faiss_indexer: FAISSIndexer instance
            reranker: CrossEncoderReranker instance
            initial_k: Number of candidates from FAISS
            final_k: Number of final results after re-ranking
        """
        self.faiss_indexer = faiss_indexer
        self.reranker = reranker
        self.initial_k = initial_k
        self.final_k = final_k
        
    def retrieve(self, query: str, return_scores=True):
        """
        Retrieve and re-rank documents
        
        Args:
            query: Query text
            return_scores: Whether to return scores
            
        Returns:
            Retrieved documents with metadata
        """
        # Step 1: FAISS retrieval (top-50)
        faiss_scores, faiss_indices = self.faiss_indexer.search(query, k=self.initial_k)
        
        # Get candidate documents
        candidates = []
        for idx in faiss_indices:
            if idx < len(self.faiss_indexer.documents):
                candidates.append(self.faiss_indexer.documents.iloc[idx]['document'])
        
        # Step 2: Cross-encoder re-ranking (top-3)
        rerank_scores, rerank_indices = self.reranker.rerank(
            query, candidates, top_k=self.final_k
        )
        
        # Get final documents
        results = []
        for i, rel_idx in enumerate(rerank_indices):
            abs_idx = faiss_indices[rel_idx]
            doc_data = self.faiss_indexer.documents.iloc[abs_idx].to_dict()
            
            result = {
                'rank': i + 1,
                'faiss_score': float(faiss_scores[rel_idx]),
                'rerank_score': float(rerank_scores[i]),
                **doc_data
            }
            results.append(result)
        
        return results

def test_reranker():
    """Test the re-ranker"""
    from faiss_indexing import FAISSIndexer
    
    # Load FAISS index
    indexer = FAISSIndexer()
    indexer.load_index()
    
    # Initialize re-ranker
    reranker = CrossEncoderReranker()
    
    # Create hybrid retriever
    hybrid = HybridRetriever(indexer, reranker)
    
    # Test query
    query = "attention mechanism in transformer neural networks"
    
    print(f"Query: {query}\\n")
    
    # Retrieve without re-ranking
    print("Top 3 from FAISS only:")
    faiss_scores, faiss_indices = indexer.search(query, k=3)
    for i, (score, idx) in enumerate(zip(faiss_scores, faiss_indices)):
        print(f"{i+1}. Score: {score:.4f}")
        print(f"   {indexer.documents.iloc[idx]['title']}")
        print()
    
    # Retrieve with re-ranking
    print("\\nTop 3 after Cross-Encoder Re-ranking:")
    results = hybrid.retrieve(query)
    for result in results:
        print(f"{result['rank']}. Rerank Score: {result['rerank_score']:.4f}")
        print(f"   FAISS Score: {result['faiss_score']:.4f}")
        print(f"   {result['title']}")
        print()

if __name__ == "__main__":
    test_reranker()