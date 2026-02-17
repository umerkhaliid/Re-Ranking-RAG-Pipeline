import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from pathlib import Path
import pickle
from tqdm import tqdm
import torch

class FAISSIndexer:
    def __init__(self, 
                 model_name='sentence-transformers/all-MiniLM-L6-v2',
                 index_dir='faiss_index'):
        """
        Initialize FAISS indexer
        
        Args:
            model_name: HuggingFace model for embeddings
            index_dir: Directory to save index
        """
        self.model_name = model_name
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(exist_ok=True)
        
        # Load embedding model
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        self.index = None
        self.documents = None
        
    def create_embeddings(self, documents, batch_size=32):
        """
        Create embeddings for documents
        
        Args:
            documents: List of text documents
            batch_size: Batch size for encoding
            
        Returns:
            numpy array of embeddings
        """
        print(f"Creating embeddings for {len(documents)} documents...")
        
        # Encode in batches
        embeddings = self.model.encode(
            documents,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        return embeddings.astype('float32')
    
    def build_index(self, embeddings, use_gpu=False):
        """
        Build FAISS index
        
        Args:
            embeddings: Document embeddings
            use_gpu: Whether to use GPU for indexing
        """
        print("Building FAISS index...")
        
        # Create FAISS index
        # Using IndexFlatIP for inner product (cosine similarity after normalization)
        index = faiss.IndexFlatIP(self.embedding_dim)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to index
        index.add(embeddings)
        
        if use_gpu and torch.cuda.is_available():
            print("Moving index to GPU...")
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        
        self.index = index
        print(f"Index built with {index.ntotal} vectors")
        
    def save_index(self, df):
        """Save FAISS index and metadata"""
        print("Saving index...")
        
        # Save FAISS index
        if hasattr(self.index, 'index'):  # GPU index
            cpu_index = faiss.index_gpu_to_cpu(self.index)
        else:
            cpu_index = self.index
            
        faiss.write_index(cpu_index, str(self.index_dir / 'faiss.index'))
        
        # Save document metadata
        df.to_csv(self.index_dir / 'documents.csv', index=False)
        
        # Save config
        config = {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'num_documents': len(df)
        }
        with open(self.index_dir / 'config.pkl', 'wb') as f:
            pickle.dump(config, f)
            
        print(f"Index saved to {self.index_dir}")
    
    def load_index(self):
        """Load FAISS index and metadata"""
        print("Loading index...")
        
        # Load FAISS index
        self.index = faiss.read_index(str(self.index_dir / 'faiss.index'))
        
        # Load documents
        self.documents = pd.read_csv(self.index_dir / 'documents.csv')
        
        # Load config
        with open(self.index_dir / 'config.pkl', 'rb') as f:
            config = pickle.load(f)
            
        print(f"Loaded index with {self.index.ntotal} vectors")
        return config
    
    def search(self, query, k=50):
        """
        Search for top-k documents
        
        Args:
            query: Query text
            k: Number of results to return
            
        Returns:
            Tuple of (scores, indices)
        """
        # Encode query
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        query_embedding = query_embedding.astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        return scores[0], indices[0]

def main():
    # Load processed data
    df = pd.read_csv('processed_data/arxiv_processed.csv')
    print(f"Loaded {len(df)} documents")
    
    # Initialize indexer
    indexer = FAISSIndexer()
    
    # Create embeddings
    embeddings = indexer.create_embeddings(df['document'].tolist())
    
    # Build index
    indexer.build_index(embeddings)
    
    # Save index
    indexer.save_index(df)
    
    # Test search
    query = "deep learning for computer vision"
    scores, indices = indexer.search(query, k=10)
    
    print("\\nTest Search Results:")
    for i, (score, idx) in enumerate(zip(scores, indices)):
        print(f"{i+1}. Score: {score:.4f}")
        print(f"   Title: {df.iloc[idx]['title']}")
        print()

if __name__ == "__main__":
    main()