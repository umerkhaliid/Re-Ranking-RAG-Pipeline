import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from rouge_score import rouge_scorer
import json
from tqdm import tqdm

class RAGEvaluator:
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
        )
    
    def recall_at_k(self, retrieved_ids: List[str], 
                    relevant_ids: List[str], k: int = 3) -> float:
        """
        Calculate Recall@k
        
        Args:
            retrieved_ids: List of retrieved document IDs
            relevant_ids: List of relevant document IDs
            k: Cut-off rank
            
        Returns:
            Recall@k score
        """
        retrieved_k = set(retrieved_ids[:k])
        relevant = set(relevant_ids)
        
        if len(relevant) == 0:
            return 0.0
        
        return len(retrieved_k & relevant) / len(relevant)
    
    def mean_reciprocal_rank(self, retrieved_ids: List[str], 
                            relevant_ids: List[str]) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR)
        
        Args:
            retrieved_ids: List of retrieved document IDs
            relevant_ids: List of relevant document IDs
            
        Returns:
            MRR score
        """
        relevant = set(relevant_ids)
        
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant:
                return 1.0 / (i + 1)
        
        return 0.0
    
    def precision_at_k(self, retrieved_ids: List[str],
                       relevant_ids: List[str], k: int = 3) -> float:
        """Calculate Precision@k"""
        retrieved_k = set(retrieved_ids[:k])
        relevant = set(relevant_ids)
        
        if len(retrieved_k) == 0:
            return 0.0
        
        return len(retrieved_k & relevant) / len(retrieved_k)
    
    def ndcg_at_k(self, retrieved_ids: List[str],
                  relevant_ids: List[str], k: int = 3) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain (NDCG@k)
        """
        relevant_set = set(relevant_ids)
        
        # Calculate DCG
        dcg = 0.0
        for i, doc_id in enumerate(retrieved_ids[:k]):
            if doc_id in relevant_set:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because rank starts at 1
        
        # Calculate IDCG (ideal DCG)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_ids), k)))
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def rouge_scores(self, generated: str, reference: str) -> Dict[str, float]:
        """Calculate ROUGE scores for answer quality"""
        scores = self.rouge_scorer.score(reference, generated)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }
    
    def evaluate_retrieval(self, 
                          results: List[Dict],
                          ground_truth: List[Dict],
                          k_values: List[int] = [1, 3, 5, 10]) -> Dict:
        """
        Evaluate retrieval performance
        
        Args:
            results: List of retrieval results
            ground_truth: List of ground truth relevant documents
            k_values: List of k values to evaluate
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {f'recall@{k}': [] for k in k_values}
        metrics.update({f'precision@{k}': [] for k in k_values})
        metrics.update({f'ndcg@{k}': [] for k in k_values})
        metrics['mrr'] = []
        
        for result, truth in zip(results, ground_truth):
            retrieved_ids = [doc['id'] for doc in result['retrieved_documents']]
            relevant_ids = truth['relevant_ids']
            
            # Calculate metrics
            metrics['mrr'].append(self.mean_reciprocal_rank(retrieved_ids, relevant_ids))
            
            for k in k_values:
                metrics[f'recall@{k}'].append(
                    self.recall_at_k(retrieved_ids, relevant_ids, k)
                )
                metrics[f'precision@{k}'].append(
                    self.precision_at_k(retrieved_ids, relevant_ids, k)
                )
                metrics[f'ndcg@{k}'].append(
                    self.ndcg_at_k(retrieved_ids, relevant_ids, k)
                )
        
        # Average metrics
        avg_metrics = {
            metric: np.mean(values) for metric, values in metrics.items()
        }
        
        return avg_metrics
    
    def compare_systems(self, 
                       baseline_results: List[Dict],
                       rerank_results: List[Dict],
                       ground_truth: List[Dict]) -> pd.DataFrame:
        """
        Compare baseline (FAISS only) vs re-ranking system
        
        Returns:
            DataFrame with comparison metrics
        """
        baseline_metrics = self.evaluate_retrieval(baseline_results, ground_truth)
        rerank_metrics = self.evaluate_retrieval(rerank_results, ground_truth)
        
        comparison = []
        for metric in baseline_metrics.keys():
            comparison.append({
                'Metric': metric,
                'Baseline (FAISS only)': baseline_metrics[metric],
                'With Re-Ranking': rerank_metrics[metric],
                'Improvement': rerank_metrics[metric] - baseline_metrics[metric],
                'Relative Improvement (%)': (
                    (rerank_metrics[metric] - baseline_metrics[metric]) / 
                    baseline_metrics[metric] * 100
                    if baseline_metrics[metric] > 0 else 0
                )
            })
        
        return pd.DataFrame(comparison)

def create_evaluation_dataset(df: pd.DataFrame, 
                              num_queries: int = 100) -> Tuple[List[str], List[Dict]]:
    """
    Create evaluation dataset with queries and ground truth
    
    This is a simplified version - in practice you'd want human-annotated queries
    """
    queries = []
    ground_truth = []
    
    # Sample papers
    sampled = df.sample(n=num_queries, random_state=42)
    
    for _, row in sampled.iterrows():
        # Create query from title (simplified - real queries would be more diverse)
        words = row['title'].split()
        if len(words) > 5:
            query = ' '.join(words[:5])
        else:
            query = row['title']
        
        queries.append(query)
        
        # Ground truth: the paper itself and similar papers in same category
        similar_papers = df[df['categories'] == row['categories']].sample(
            n=min(5, len(df[df['categories'] == row['categories']])),
            random_state=42
        )
        
        ground_truth.append({
            'query': query,
            'relevant_ids': [row['id']] + similar_papers['id'].tolist()
        })
    
    return queries, ground_truth

def main():
    """Run evaluation"""
    from rag_pipeline import RAGPipeline
    from faiss_indexing import FAISSIndexer
    from cross_encoder_reranker import CrossEncoderReranker
    
    print("Loading components...")
    indexer = FAISSIndexer()
    indexer.load_index()
    
    reranker = CrossEncoderReranker()
    pipeline = RAGPipeline(indexer, reranker)
    
    # Create evaluation dataset
    print("Creating evaluation dataset...")
    df = pd.read_csv('processed_data/arxiv_processed.csv')
    queries, ground_truth = create_evaluation_dataset(df, num_queries=50)
    
    # Run evaluation
    evaluator = RAGEvaluator()
    
    print("\\nEvaluating system...")
    results = []
    for query in tqdm(queries):
        result = pipeline.query(query, return_metadata=True)
        results.append(result)
    
    # Calculate metrics
    metrics = evaluator.evaluate_retrieval(results, ground_truth)
    
    print("\\nEvaluation Results:")
    print("-" * 50)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Save results
    with open('evaluation_results.json', 'w') as f:
        json.dump({
            'metrics': metrics,
            'queries': queries
        }, f, indent=2)

if __name__ == "__main__":
    main()