import json
import pandas as pd
from pathlib import Path
import re
from tqdm import tqdm

class ArxivDataProcessor:
    def __init__(self, data_path='arxiv-metadata-oai-snapshot.json', 
                 output_dir='processed_data'):
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def clean_text(self, text):
        """Clean text by removing special characters and extra whitespace"""
        if not text:
            return ""
        # Remove LaTeX commands
        text = re.sub(r'\\[a-zA-Z]+\\{[^}]*\\}', '', text)
        # Remove extra whitespace
        text = re.sub(r'\\s+', ' ', text)
        return text.strip()
    
    def load_and_process(self, max_papers=100000, min_abstract_len=100):
        """
        Load and process arXiv papers
        
        Args:
            max_papers: Maximum number of papers to process
            min_abstract_len: Minimum abstract length to keep
        """
        print(f"Loading arXiv dataset from {self.data_path}...")
        
        papers = []
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f, desc="Loading papers")):
                if i >= max_papers:
                    break
                
                try:
                    paper = json.loads(line)
                    
                    # Extract relevant fields
                    abstract = self.clean_text(paper.get('abstract', ''))
                    
                    # Filter by abstract length
                    if len(abstract) < min_abstract_len:
                        continue
                    
                    papers.append({
                        'id': paper.get('id', ''),
                        'title': self.clean_text(paper.get('title', '')),
                        'abstract': abstract,
                        'categories': paper.get('categories', ''),
                        'authors': paper.get('authors', ''),
                        'year': paper.get('update_date', '')[:4] if paper.get('update_date') else ''
                    })
                    
                except json.JSONDecodeError:
                    continue
        
        print(f"Loaded {len(papers)} papers")
        
        # Create DataFrame
        df = pd.DataFrame(papers)
        
        # Create document text (title + abstract)
        df['document'] = df['title'] + ' ' + df['abstract']
        
        # Save processed data
        output_path = self.output_dir / 'arxiv_processed.csv'
        df.to_csv(output_path, index=False)
        print(f"Saved processed data to {output_path}")
        
        # Print statistics
        print("\\nDataset Statistics:")
        print(f"Total papers: {len(df)}")
        print(f"Average abstract length: {df['abstract'].str.len().mean():.0f} chars")
        print(f"Categories distribution:")
        print(df['categories'].value_counts().head(10))
        
        return df

if __name__ == "__main__":
    processor = ArxivDataProcessor()
    df = processor.load_and_process(max_papers=100000)
    print("\\nData preprocessing complete!")