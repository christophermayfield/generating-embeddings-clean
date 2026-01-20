from dotenv import load_dotenv
import os
from cohere import ClientV2
import time
import numpy as np
import pandas as pd
import json
from typing import List, Dict, Any
from generate import collect_arxiv_papers, categories
# Load environment variables
load_dotenv()
def initialize_cohere_client() -> ClientV2:
    """Initialize and return the Cohere client with API key validation."""
    cohere_api_key = os.getenv('COHERE_API_KEY')
    if not cohere_api_key:
        raise ValueError(
            "COHERE_API_KEY not found. Please create a .env file with your API key.\n"
            "See https://dashboard.cohere.com for instructions on getting your key."
        )
    return ClientV2(api_key=cohere_api_key)
def collect_papers(max_papers_per_category: int = 10) -> pd.DataFrame:
    """Collect papers from arXiv and return as a DataFrame."""
    all_papers = []
    for category_code, category_name in categories:
        print(f"Collecting up to {max_papers_per_category} papers from {category_name}...")
        try:
            papers = collect_arxiv_papers(category_code, max_results=max_papers_per_category)
            all_papers.extend(papers)
            print(f"  ✓ Collected {len(papers)} papers")
        except Exception as e:
            print(f"  ✗ Error collecting papers from {category_name}: {str(e)}")
    return pd.DataFrame(all_papers)
def generate_embeddings(co: ClientV2, texts: List[str], batch_size: int = 32) -> np.ndarray:
    """Generate embeddings for a list of texts using Cohere's API with retry logic."""
    all_embeddings = []
    total_batches = (len(texts) + batch_size - 1) // batch_size
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        current_batch = i // batch_size + 1
        print(f"Processing batch {current_batch}/{total_batches} ({len(batch)} texts)...")
        
        for attempt in range(3):  # Retry up to 3 times
            try:
                response = co.embed(
                    texts=batch,
                    model='embed-v4.0',
                    input_type='search_document',
                    embedding_types=['float']
                )
                all_embeddings.extend(response.embeddings.float_)
                time.sleep(1)  # Small delay between batches
                break
            except Exception as e:
                if "rate limit" in str(e).lower() and attempt < 2:
                    wait_time = 30 * (attempt + 1)
                    print(f"  ⏳ Rate limited. Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"  ❌ Failed to process batch after {attempt + 1} attempts: {str(e)}")
                    raise
    
    return np.array(all_embeddings)
def save_results(df: pd.DataFrame, embeddings: np.ndarray) -> None:
    """Save the results to CSV and JSON formats."""
    # Add embeddings to DataFrame
    df['embedding_cohere'] = list(embeddings)
    
    # Save to CSV
    csv_filename = 'arxiv_papers_with_embeddings.csv'
    df.to_csv(csv_filename, index=False)
    print(f"\n✅ Saved {len(df)} papers with embeddings to {csv_filename}")
    print(f"   File size: {os.path.getsize(csv_filename)/1024:.1f} KB")
    
    # Save in vector DB format
    vector_db_data = [{
        'id': row['arxiv_id'],
        'embedding': row['embedding_cohere'].tolist(),
        'metadata': {
            'title': row['title'],
            'abstract': (row['abstract'][:497] + '...') if len(row['abstract']) > 500 else row['abstract'],
            'authors': ', '.join(row['authors'][:3]) + (' et al.' if len(row['authors']) > 3 else ''),
            'category': row['category'],
            'published': str(row['published'])[:10]  # Just the date part
        }
    } for _, row in df.iterrows()]
    json_filename = 'arxiv_papers_vector_db_format.json'
    with open(json_filename, 'w') as f:
        json.dump(vector_db_data, f, indent=2)
    print(f"✅ Saved vector DB data to {json_filename}")
    print(f"   File size: {os.path.getsize(json_filename)/1024:.1f} KB")
def main():
    """Main function to execute the embedding generation pipeline."""
    print("🚀 Starting arXiv Paper Embedding Generator")
    print("=" * 50)
    
    try:
        # Initialize Cohere client
        print("\n🔑 Initializing Cohere client...")
        co = initialize_cohere_client()
        
        # Step 1: Collect papers
        print("\n📚 Collecting papers from arXiv...")
        df = collect_papers(max_papers_per_category=10)  # Start with 10 per category for testing
        if len(df) == 0:
            print("❌ No papers were collected. Exiting.")
            return
            
        print(f"\n✅ Successfully collected {len(df)} papers from arXiv")
        
        # Step 2: Generate embeddings
        print("\n🧠 Generating embeddings (this may take a few minutes)...")
        start_time = time.time()
        embeddings = generate_embeddings(co, df['abstract'].tolist())
        elapsed = time.time() - start_time
        
        print(f"\n✨ Embedding generation completed in {elapsed/60:.1f} minutes")
        print(f"   Shape of embeddings: {embeddings.shape}")
        print(f"   Average time per paper: {elapsed/len(df):.2f} seconds")
        
        # Step 3: Save results
        print("\n💾 Saving results...")
        save_results(df, embeddings)
        
        print("\n🎉 All done! Your embeddings are ready to use.")
        
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        raise
if __name__ == "__main__":
    main()