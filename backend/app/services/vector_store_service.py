"""
Vector Store Service - Manages Pinecone vector database operations

PURPOSE:
This service manages all interactions with Pinecone vector database:
1. Create and configure Pinecone index
2. Store embeddings (vectors) in Pinecone
3. Search for similar vectors
4. Update and delete vectors
5. Get statistics

"""
from pathlib import Path
import sys

backend_path = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(backend_path))

import time
from typing import List, Dict, Any, Optional, Tuple
from pinecone import Pinecone, ServerlessSpec
from backend.app.config import settings

# VECTOR STORE SERVICE CLASS

class VectorStoreService:
    """
    Service for managing Pinecone vector database operations.
    
    """
    
    def __init__(self):
        """
        Initialize the vector store service.

        """
        print(" Initializing Pinecone Vector Store...")
        
        # Initialize Pinecone client
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        
        # Get index name from config
        self.index_name = settings.pinecone_index_name
        
        # Get or create index
        self.index = self._get_or_create_index()
        
        print(f" Vector Store initialized")
        print(f"   Index: {self.index_name}")
        print(f"   Dimension: {settings.embedding_dimension}")
    
    
    def _get_or_create_index(self):
        """
        Get existing index or create a new one.
        
        """
        # Check if index already exists
        existing_indexes = self.pc.list_indexes()
        
        if self.index_name not in [idx.name for idx in existing_indexes]:
            print(f" Creating new Pinecone index: {self.index_name}")
            
            # Create new index
            self.pc.create_index(
                name=self.index_name,
                dimension=settings.embedding_dimension,
                metric="cosine",  # Use cosine similarity
                spec=ServerlessSpec(
                    cloud="aws",
                    region=settings.pinecone_environment
                )
            )
            
            # Wait for index to be ready
            print(" Waiting for index to be ready...")
            time.sleep(10)  # Give it time to initialize
            
            print(f" Index '{self.index_name}' created successfully!")
        else:
            print(f" Using existing index: {self.index_name}")
        
        # Connect to index
        return self.pc.Index(self.index_name)
    
    
    def upsert_vectors(
        self,
        vectors: List[Tuple[str, List[float], Dict[str, Any]]],
        namespace: str = "",
        batch_size: int = 100,
        show_progress: bool = True
    ) -> Dict[str, int]:
        """
        Insert or update vectors in Pinecone.
        
        """
        if not vectors:
            return {"upserted_count": 0}
        
        total_vectors = len(vectors)
        upserted_count = 0
        
        if show_progress:
            print(f" Upserting {total_vectors} vectors to Pinecone...")
        
        # Process in batches
        for i in range(0, total_vectors, batch_size):
            batch = vectors[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            total_batches = (total_vectors + batch_size - 1) // batch_size
            
            if show_progress:
                print(f"   Batch {batch_num}/{total_batches} ({len(batch)} vectors)...")
            
            try:
                # Upsert batch to Pinecone
                self.index.upsert(
                    vectors=batch,
                    namespace=namespace
                )
                upserted_count += len(batch)
                
            except Exception as e:
                print(f" Error upserting batch {batch_num}: {str(e)}")
                raise
        
        if show_progress:
            print(f" Successfully upserted {upserted_count} vectors!")
        
        return {"upserted_count": upserted_count}
    
    
    def query_similar(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        namespace: str = "",
        filter_dict: Optional[Dict[str, Any]] = None,
        include_metadata: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Find the most similar vectors to a query embedding.
        """
        try:
            # Query Pinecone
            response = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                namespace=namespace,
                filter=filter_dict,
                include_metadata=include_metadata
            )
            
            # Format results
            matches = []
            for match in response.matches:
                result = {
                    "id": match.id,
                    "score": match.score,
                }
                
                if include_metadata and hasattr(match, 'metadata'):
                    result["metadata"] = match.metadata
                
                matches.append(result)
            
            return matches
            
        except Exception as e:
            print(f" Error querying Pinecone: {str(e)}")
            raise
    
    
    def delete_vectors(
        self,
        ids: List[str],
        namespace: str = ""
    ) -> Dict[str, int]:
        """
        Delete vectors from Pinecone by their IDs.
        
          WHEN TO USE:
        - Removing outdated articles
        - Deleting specific chunks
        - Cleaning up test data
        
        """
        if not ids:
            return {"deleted_count": 0}
        
        try:
            print(f"  Deleting {len(ids)} vectors from Pinecone...")
            
            self.index.delete(
                ids=ids,
                namespace=namespace
            )
            
            print(f" Successfully deleted {len(ids)} vectors!")
            
            return {"deleted_count": len(ids)}
            
        except Exception as e:
            print(f" Error deleting vectors: {str(e)}")
            raise
    
    
    def delete_by_filter(
        self,
        filter_dict: Dict[str, Any],
        namespace: str = ""
    ) -> Dict[str, str]:
        """
        Delete vectors by metadata filter.
      
        """
        try:
            print(f"  Deleting vectors with filter: {filter_dict}")
            
            self.index.delete(
                filter=filter_dict,
                namespace=namespace
            )
            
            print(f" Vectors deleted successfully!")
            
            return {"status": "deleted"}
            
        except Exception as e:
            print(f" Error deleting vectors: {str(e)}")
            raise
    
    
    def get_index_stats(self, namespace: str = "") -> Dict[str, Any]:
        """
        Get statistics about the Pinecone index.
        
        """
        try:
            stats = self.index.describe_index_stats()
            
            return {
                "total_vector_count": stats.total_vector_count,
                "dimension": stats.dimension,
                "index_fullness": stats.index_fullness,
                "namespaces": stats.namespaces
            }
            
        except Exception as e:
            print(f" Error getting index stats: {str(e)}")
            raise
    
    
    def fetch_vectors(
        self,
        ids: List[str],
        namespace: str = ""
    ) -> Dict[str, Dict[str, Any]]:
        """
        Fetch vectors by their IDs.
        
        """
        try:
            response = self.index.fetch(
                ids=ids,
                namespace=namespace
            )
            
            return response.vectors
            
        except Exception as e:
            print(f" Error fetching vectors: {str(e)}")
            raise

# HELPER FUNCTIONS

def create_vector_store_service() -> VectorStoreService:
    """
    Factory function to create a vector store service instance.
    
    """
    return VectorStoreService()

# TESTING AND EXAMPLES

if __name__ == "__main__":
    """
    Test the vector store service

    """
    print("=" * 70)
    print(" TESTING VECTOR STORE SERVICE")
    print("=" * 70)
    
    try:
        # Test 1: Initialize service
        print("\n1️  Initializing Vector Store Service...")
        service = VectorStoreService()
        
        # Test 2: Get index stats
        print("\n2️  Test: Getting index statistics...")
        stats = service.get_index_stats()
        print(f"   Total vectors: {stats['total_vector_count']}")
        print(f"   Dimension: {stats['dimension']}")
        print(f"   Index fullness: {stats['index_fullness']:.4f}")
        
        # Test 3: Create sample embeddings
        print("\n3️  Test: Creating sample embeddings...")
        import random
        
        # Create 3 sample vectors (normally these come from embedding_service)
        sample_vectors = [
            (
                f"test_doc_chunk_{i}",
                [random.random() for _ in range(settings.embedding_dimension)],
                {
                    "text": f"This is test chunk {i}",
                    "document_id": 999,
                    "chunk_index": i
                }
            )
            for i in range(3)
        ]
        
        # Test 4: Upsert vectors
        print("\n4️  Test: Upserting sample vectors...")
        result = service.upsert_vectors(sample_vectors)
        print(f"   Upserted: {result['upserted_count']} vectors")
        
        # Wait for vectors to be indexed
        print("\n Waiting for vectors to be indexed...")
        time.sleep(2)
        
        # Test 5: Query similar vectors
        print("\n5️  Test: Querying for similar vectors...")
        query_vector = [random.random() for _ in range(settings.embedding_dimension)]
        matches = service.query_similar(query_vector, top_k=3)
        print(f"   Found {len(matches)} matches:")
        for i, match in enumerate(matches, 1):
            print(f"   {i}. ID: {match['id']}, Score: {match['score']:.4f}")
            if 'metadata' in match:
                print(f"      Text: {match['metadata'].get('text', 'N/A')}")
        
        # Test 6: Fetch specific vectors
        print("\n6️  Test: Fetching specific vectors...")
        ids_to_fetch = [v[0] for v in sample_vectors[:2]]
        fetched = service.fetch_vectors(ids_to_fetch)
        print(f"   Fetched {len(fetched)} vectors:")
        for vec_id, vec_data in fetched.items():
            print(f"   - {vec_id}: {vec_data['metadata']['text']}")
        
        # Test 7: Delete test vectors
        print("\n7️  Test: Cleaning up test vectors...")
        ids_to_delete = [v[0] for v in sample_vectors]
        delete_result = service.delete_vectors(ids_to_delete)
        print(f"   Deleted: {delete_result['deleted_count']} vectors")
        
        # Test 8: Final stats
        print("\n8️  Test: Final statistics...")
        final_stats = service.get_index_stats()
        print(f"   Total vectors after cleanup: {final_stats['total_vector_count']}")
        
        print("\n" + "=" * 70)
        print(" ALL TESTS PASSED!")
        print("=" * 70)
        print("\n Your Pinecone index is ready to use!")
        
    except Exception as e:
        print("\n" + "=" * 70)
        print(f" ERROR: {str(e)}")
        print("=" * 70)
        print("\n Make sure:")
        print("   1. PINECONE_API_KEY is set in .env file")
        print("   2. PINECONE_ENVIRONMENT is correct (e.g., 'us-east-1')")
        print("   3. You have internet connection")
        print("   4. Your Pinecone account is active")