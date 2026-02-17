from faiss_indexing import FAISSIndexer
from cross_encoder_reranker import CrossEncoderReranker, HybridRetriever
from typing import List, Dict
import json

class RAGPipeline:
    def __init__(self, 
                 faiss_indexer: FAISSIndexer,
                 reranker: CrossEncoderReranker,
                 initial_k: int = 50,
                 final_k: int = 3,
                 llm_provider: str = 'anthropic'):
        """
        Complete RAG pipeline
        
        Args:
            faiss_indexer: FAISS indexer instance
            reranker: Cross-encoder re-ranker instance
            initial_k: Number of candidates from FAISS
            final_k: Number of documents after re-ranking
            llm_provider: LLM provider ('anthropic', 'openai', or 'local')
        """
        self.hybrid_retriever = HybridRetriever(
            faiss_indexer, reranker, initial_k, final_k
        )
        self.llm_provider = llm_provider
        
    def format_context(self, retrieved_docs: List[Dict]) -> str:
        """Format retrieved documents as context"""
        context_parts = []
        for i, doc in enumerate(retrieved_docs):
            context_parts.append(
                f"Document {i+1}:\\n"
                f"Title: {doc['title']}\\n"
                f"Content: {doc['abstract']}\\n"
            )
        return "\\n".join(context_parts)
    
    def generate_answer_anthropic(self, query: str, context: str) -> str:
        """
        Generate answer using Claude API
        Note: Requires ANTHROPIC_API_KEY environment variable
        """
        try:
            import anthropic
            import os
            
            client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
            
            prompt = f"""Based on the following research papers, answer the question.

Context:
{context}

Question: {query}

Provide a comprehensive answer based on the given papers. Include specific details and cite which papers support your answer."""

            message = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}]
            )
            
            return message.content[0].text
            
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    def generate_answer_mock(self, query: str, context: str) -> str:
        """Mock answer generation for testing without API"""
        return f"""Based on the retrieved papers:

The question asks about: {query}

Key findings from the papers:
- Multiple papers discuss this topic in the context of recent research
- The retrieved documents provide relevant background and methodology
- Specific techniques and approaches are detailed in the abstracts

[Note: This is a mock response. Configure LLM provider for actual generation]"""
    
    def query(self, query: str, return_metadata: bool = False) -> Dict:
        """
        Complete RAG query pipeline
        
        Args:
            query: User query
            return_metadata: Whether to return retrieval metadata
            
        Returns:
            Dictionary with answer and optional metadata
        """
        # Step 1: Retrieve and re-rank
        retrieved_docs = self.hybrid_retriever.retrieve(query)
        
        # Step 2: Format context
        context = self.format_context(retrieved_docs)
        
        # Step 3: Generate answer
        if self.llm_provider == 'anthropic':
            answer = self.generate_answer_anthropic(query, context)
        else:
            answer = self.generate_answer_mock(query, context)
        
        result = {'answer': answer}
        
        if return_metadata:
            result['retrieved_documents'] = retrieved_docs
            result['context'] = context
        
        return result
    
    def batch_query(self, queries: List[str]) -> List[Dict]:
        """Process multiple queries"""
        results = []
        for query in queries:
            results.append(self.query(query))
        return results

def main():
    """Demo the complete RAG pipeline"""
    print("Initializing RAG Pipeline...")
    
    # Load components
    indexer = FAISSIndexer()
    indexer.load_index()
    
    reranker = CrossEncoderReranker()
    
    # Create pipeline
    pipeline = RAGPipeline(indexer, reranker, llm_provider='mock')
    
    # Test queries
    queries = [
        "What are the latest advances in attention mechanisms for transformers?",
        "How does BERT pre-training work?",
        "What are the applications of graph neural networks?"
    ]
    
    print("\\nRunning test queries...\\n")
    
    for i, query in enumerate(queries):
        print(f"Query {i+1}: {query}")
        print("-" * 80)
        
        result = pipeline.query(query, return_metadata=True)
        
        print("\\nRetrieved Papers:")
        for doc in result['retrieved_documents']:
            print(f"  - {doc['title']} (Score: {doc['rerank_score']:.4f})")
        
        print(f"\\nAnswer:\\n{result['answer']}")
        print("\\n" + "="*80 + "\\n")

if __name__ == "__main__":
    main()