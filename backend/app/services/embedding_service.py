"""
Embedding Service - Converts text to vector embeddings using OpenAI

PURPOSE:
This service converts text into numerical vectors (embeddings) that can be:
1. Stored in Pinecone vector database
2. Compared for similarity
3. Used for semantic search
"""

from pathlib import Path
import sys

backend_path = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(backend_path))

import time
from typing import List, Optional, Dict, Any
from openai import OpenAI
from backend.app.config import settings
from backend.app.utils.text_processing import count_tokens

# EMBEDDING SERVICE CLASS

class EmbeddingService:
    """
    Service for creating text embeddings using OpenAI API.
    
    """
    
    def __init__(self):
        """
        Initialize the embedding service.
        
        Sets up:
        - OpenAI client with API key
        - Model name from config
        - Embedding dimension (1536 for text-embedding-3-small)
        """
        # Initialize OpenAI client
        self.client = OpenAI(api_key=settings.openai_api_key)
        
        # Get model settings from config
        self.model = settings.embedding_model
        self.dimension = settings.embedding_dimension
        
        print(f"   Embedding Service initialized")
        print(f"   Model: {self.model}")
        print(f"   Dimension: {self.dimension}")
    
    
    def create_embedding(
        self, 
        text: str,
        retry_attempts: int = 3,
        retry_delay: float = 1.0
    ) -> List[float]:
        """
        Create an embedding for a single text string.
        
        WHAT IT DOES:
        Converts text into a vector of numbers that represents its meaning.
        
        """
        # Validate input
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        # Clean text
        text = text.strip()
        
        # Try to create embedding with retries
        for attempt in range(retry_attempts):
            try:
                # Call OpenAI API
                response = self.client.embeddings.create(
                    model=self.model,
                    input=text,
                    encoding_format="float"  # Return as list of floats
                )
                
                # Extract embedding from response
                embedding = response.data[0].embedding
                
                # Validate embedding dimension
                if len(embedding) != self.dimension:
                    raise ValueError(
                        f"Expected embedding dimension {self.dimension}, "
                        f"got {len(embedding)}"
                    )
                
                return embedding
            
            except Exception as e:
                # If this was the last attempt, raise the error
                if attempt == retry_attempts - 1:
                    raise Exception(f"Failed to create embedding after {retry_attempts} attempts: {str(e)}")
                
                # Wait before retrying
                print(f"  Attempt {attempt + 1} failed, retrying in {retry_delay}s...")
                time.sleep(retry_delay)
    
    
    def create_embeddings_batch(
        self,
        texts: List[str],
        batch_size: int = 100,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Create embeddings for multiple texts efficiently.
        
        """
        # Validate input
        if not texts:
            return []
        
        # Remove empty texts
        texts = [t.strip() for t in texts if t and t.strip()]
        
        if not texts:
            return []
        
        total_texts = len(texts)
        all_embeddings = []
        
        if show_progress:
            print(f" Creating embeddings for {total_texts} texts...")
        
        # Process in batches
        for i in range(0, total_texts, batch_size):
            batch = texts[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            total_batches = (total_texts + batch_size - 1) // batch_size
            
            if show_progress:
                print(f"   Processing batch {batch_num}/{total_batches} ({len(batch)} texts)...")
            
            try:
                # Call OpenAI API with batch
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                    encoding_format="float"
                )
                
                # Extract embeddings
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
                
            except Exception as e:
                print(f" Error processing batch {batch_num}: {str(e)}")
                raise
        
        if show_progress:
            print(f" Created {len(all_embeddings)} embeddings successfully!")
        
        return all_embeddings
    
    
    def get_embedding_metadata(self, text: str) -> Dict[str, Any]:
        """
        Get embedding along with metadata (token count, cost estimate, etc.)

        """
        # Create embedding
        start_time = time.time()
        embedding = self.create_embedding(text)
        elapsed_time = time.time() - start_time
        
        # Count tokens
        token_count = count_tokens(text, model=self.model)
        
        cost_per_1k_tokens = 0.00002
        estimated_cost = (token_count / 1000) * cost_per_1k_tokens
        
        return {
            "embedding": embedding,
            "token_count": token_count,
            "char_count": len(text),
            "estimated_cost": estimated_cost,
            "model": self.model,
            "dimension": len(embedding),
            "elapsed_time": elapsed_time
        }
    
    
    def calculate_similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        """
        # Validate dimensions match
        if len(embedding1) != len(embedding2):
            raise ValueError("Embeddings must have the same dimension")
        
        # Calculate dot product
        dot_product = sum(a * b for a, b in zip(embedding1, embedding2))
        
        # Calculate magnitudes
        magnitude1 = sum(a * a for a in embedding1) ** 0.5
        magnitude2 = sum(b * b for b in embedding2) ** 0.5
        
        # Calculate cosine similarity
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        similarity = dot_product / (magnitude1 * magnitude2)
        
        return similarity

# HELPER FUNCTIONS

def create_embedding_service() -> EmbeddingService:
    """
     Function to create an embedding service instance.
    
    """
    return EmbeddingService()

# TESTING AND EXAMPLES

if __name__ == "__main__":
    """
    Test the embedding service

    """
    print("=" * 70)
    print(" TESTING EMBEDDING SERVICE")
    print("=" * 70)
    
    try:
        # Initialize service
        print("\n1️  Initializing Embedding Service...")
        service = EmbeddingService()
        
        # Test 1: Single embedding
        print("\n2️ Test: Creating single embedding...")
        text = "Python is a high-level programming language"
        embedding = service.create_embedding(text)
        print(f"   Text: '{text}'")
        print(f"   Embedding dimension: {len(embedding)}")
        print(f"   First 5 values: {embedding[:5]}")
        
        # Test 2: Embedding with metadata
        print("\n3️  Test: Embedding with metadata...")
        metadata = service.get_embedding_metadata(text)
        print(f"   Token count: {metadata['token_count']}")
        print(f"   Character count: {metadata['char_count']}")
        print(f"   Estimated cost: ${metadata['estimated_cost']:.8f}")
        print(f"   Time taken: {metadata['elapsed_time']:.3f}s")
        
        # Test 3: Batch embeddings
        print("\n4️  Test: Batch embeddings...")
        texts = [
            "Python is a programming language",
            "Machine learning is awesome",
            "Data science uses statistics"
        ]
        embeddings = service.create_embeddings_batch(texts, show_progress=True)
        print(f"   Created {len(embeddings)} embeddings")
        
        # Test 4: Similarity calculation
        print("\n5️  Test: Similarity calculation...")
        emb1 = service.create_embedding("dog")
        emb2 = service.create_embedding("puppy")
        emb3 = service.create_embedding("car")
        
        sim_dog_puppy = service.calculate_similarity(emb1, emb2)
        sim_dog_car = service.calculate_similarity(emb1, emb3)
        
        print(f"   Similarity between 'dog' and 'puppy': {sim_dog_puppy:.4f}")
        print(f"   Similarity between 'dog' and 'car': {sim_dog_car:.4f}")
        
        # Test 5: Cost estimation
        print("\n6️  Test: Cost estimation for Wikipedia article...")
        sample_article = "Python is a programming language. " * 100  # ~300 words
        metadata = service.get_embedding_metadata(sample_article)
        print(f"   Article length: {metadata['char_count']} characters")
        print(f"   Token count: {metadata['token_count']}")
        print(f"   Cost for 1 article: ${metadata['estimated_cost']:.6f}")
        print(f"   Cost for 100 articles: ${metadata['estimated_cost'] * 100:.4f}")
        print(f"   Cost for 1000 articles: ${metadata['estimated_cost'] * 1000:.2f}")
        
        print("\n" + "=" * 70)
        print(" ALL TESTS PASSED!")
        print("=" * 70)
        
    except Exception as e:
        print("\n" + "=" * 70)
        print(f" ERROR: {str(e)}")
        print("=" * 70)
        print("\n Make sure:")
        print("   1. OPENAI_API_KEY is set in .env file")
        print("   2. You have internet connection")
        print("   3. Your OpenAI account has credits")