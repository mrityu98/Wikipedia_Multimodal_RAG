"""
Retriever - Finds relevant content for user queries
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from backend.app.config import settings
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.vector_store_service import VectorStoreService
from backend.app.models.database import DatabaseManager, Document, Chunk, Image, Table

# RETRIEVER CLASS

class Retriever:
    """
    Retrieves relevant content for user queries.
    
    HOW IT WORKS:
    1. Convert user query to embedding
    2. Search Pinecone for similar embeddings
    3. Get full chunk details from SQLite
    4. Optionally get related images and tables
    5. Return ranked results
    
    """
    
    def __init__(self):
        """Initialize retriever with required services."""
        print(" Initializing Retriever...")
        
        # Initialize services
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStoreService()
        self.db_manager = DatabaseManager(settings.database_url)
        
        print(" Retriever initialized!")
    
    
    def retrieve_similar_chunks(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks similar to the query.
        
        Args:
            query: User's question
            top_k: Number of results to return
            min_similarity: Minimum similarity score (0-1)

        """
        print(f"\n Retrieving chunks for query: '{query}'")
        
        # Step 1: Convert query to embedding
        print("   1️  Creating query embedding...")
        query_embedding = self.embedding_service.create_embedding(query)
        
        # Step 2: Search Pinecone
        print(f"   2️  Searching Pinecone (top_k={top_k})...")
        similar_vectors = self.vector_store.query_similar(
            query_embedding=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        if not similar_vectors:
            print("    No results found")
            return []
        
        print(f"   Found {len(similar_vectors)} similar vectors")
        
        # Step 3: Get chunk details from SQLite
        print("   3️  Fetching chunk details from database...")
        session = self.db_manager.get_session()
        
        results = []
        try:
            for match in similar_vectors:
                # Filter by minimum similarity
                if match['score'] < min_similarity:
                    continue
                
                # Extract chunk ID from vector ID
                # Format: "doc_1_chunk_5" → extract chunk ID from metadata
                chunk_id = match['metadata'].get('chunk_id')
                
                if not chunk_id:
                    continue
                
                # Get chunk from database
                chunk = session.query(Chunk).filter(Chunk.id == chunk_id).first()
                
                if not chunk:
                    continue
                
                # Get parent document
                document = session.query(Document).filter(Document.id == chunk.document_id).first()
                
                # Format result
                result = {
                    'chunk_id': chunk.id,
                    'chunk_text': chunk.chunk_text,
                    'similarity_score': match['score'],
                    'document_id': chunk.document_id,
                    'document_title': document.title if document else "Unknown",
                    'source_url': document.source_url if document else "",
                    'chunk_index': chunk.chunk_index,
                    'token_count': chunk.token_count
                }
                
                results.append(result)
            
            print(f"   Retrieved {len(results)} chunks with details")
            
            # Sort by similarity score (highest first)
            results.sort(key=lambda x: x['similarity_score'], reverse=True)
            
            return results
            
        finally:
            session.close()
    
    
    def retrieve_multimodal(
        self,
        query: str,
        top_k: int = 5,
        include_images: bool = True,
        include_tables: bool = True
    ) -> Dict[str, Any]:
        """
        Retrieve chunks AND related images/tables.

        """
        print(f"\n Multimodal retrieval for: '{query}'")
        
        # Step 1: Get relevant chunks
        chunks = self.retrieve_similar_chunks(query, top_k=top_k)
        
        if not chunks:
            return {
                'chunks': [],
                'images': [],
                'tables': [],
                'document_ids': []
            }
        
        # Step 2: Collect unique document IDs
        document_ids = list(set(chunk['document_id'] for chunk in chunks))
        print(f"  Found content from {len(document_ids)} document(s)")
        
        session = self.db_manager.get_session()
        
        images = []
        tables = []
        
        try:
            # Step 3: Get images from these documents
            if include_images:
                print(f"    Fetching images...")
                images_query = session.query(Image).filter(
                    Image.document_id.in_(document_ids)
                ).all()
                
                images = [
                   {
        'id': img.id,
        'document_id': img.document_id,
        'image_url': img.image_url,
        'local_path': img.local_path,
        'caption': img.caption,
        'alt_text': img.alt_text,
        'width': img.width,
        'height': img.height,
        'file_size': img.file_size,  # ADDED
        'created_at': img.created_at  # ADDED
    }
                    for img in images_query
                ]
                
                print(f"   Found {len(images)} image(s)")
            
            # Step 4: Get tables from these documents
            if include_tables:
                print(f"   Fetching tables...")
                tables_query = session.query(Table).filter(
                    Table.document_id.in_(document_ids)
                ).all()
                
                tables = [
                    {
        'id': tbl.id,
        'document_id': tbl.document_id,
        'table_data': tbl.table_data,
        'caption': tbl.caption,
        'table_index': tbl.table_index,
        'num_rows': tbl.num_rows,
        'num_columns': tbl.num_columns,
        'created_at': tbl.created_at  # ADDED
    }
                    for tbl in tables_query
                ]
                
                print(f"  Found {len(tables)} table(s)")
            
            return {
                'chunks': chunks,
                'images': images,
                'tables': tables,
                'document_ids': document_ids
            }
            
        finally:
            session.close()
    
    
    def get_context_string(
        self,
        chunks: List[Dict[str, Any]],
        max_length: Optional[int] = None
    ) -> str:
        """
        Convert retrieved chunks into a context string for GPT.
            
        """
        if not chunks:
            return ""
        
        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            # Format: [Source] Content
            part = f"[Source {i}: {chunk['document_title']}]\n{chunk['chunk_text']}\n"
            context_parts.append(part)
        
        context = "\n".join(context_parts)
        
        # Truncate if needed
        if max_length and len(context) > max_length:
            context = context[:max_length] + "...[truncated]"
        
        return context

# HELPER FUNCTIONS

def create_retriever() -> Retriever:
    """
    Factory function to create a retriever instance.

    """
    return Retriever()

# TESTING AND EXAMPLES

if __name__ == "__main__":
    """
    Test the retriever
    
    Run: python backend/app/core/retriever.py
    """
    print("=" * 70)
    print(" TESTING RETRIEVER")
    print("=" * 70)
    
    try:
        # Initialize retriever
        print("\n1️  Initializing Retriever...")
        retriever = Retriever()
        
        # Test query
        test_query = "What is Python programming?"
        
        print(f"\n2️  Test Query: '{test_query}'")
        print("   (Note: This requires data in Pinecone and SQLite)")
        print("   If no results, run ingestion first!")
        
        # Test simple retrieval
        print("\n3️  Testing simple retrieval...")
        results = retriever.retrieve_similar_chunks(test_query, top_k=3)
        
        if results:
            print(f"\n   Found {len(results)} results:")
            for i, result in enumerate(results, 1):
                print(f"\n   Result {i}:")
                print(f"   - Score: {result['similarity_score']:.4f}")
                print(f"   - Document: {result['document_title']}")
                print(f"   - Text preview: {result['chunk_text'][:100]}...")
        else:
            print("\n    No results found. Database might be empty.")
            print("   Run Wikipedia ingestion first to add data!")
        
        # Test multimodal retrieval
        print("\n4️  Testing multimodal retrieval...")
        multimodal_results = retriever.retrieve_multimodal(
            test_query,
            top_k=3,
            include_images=True,
            include_tables=True
        )
        
        print(f"\n   Multimodal Results:")
        print(f"   - Chunks: {len(multimodal_results['chunks'])}")
        print(f"   - Images: {len(multimodal_results['images'])}")
        print(f"   - Tables: {len(multimodal_results['tables'])}")
        print(f"   - Documents: {len(multimodal_results['document_ids'])}")
        
        # Test context string
        if results:
            print("\n5️  Testing context string generation...")
            context = retriever.get_context_string(results, max_length=500)
            print(f"\n   Context preview:")
            print(f"   {context[:300]}...")
        
        print("\n" + "=" * 70)
        print(" RETRIEVER TESTS COMPLETED!")
        print("=" * 70)
        
        if not results:
            print("\n To see real results:")
            print("   1. Run Wikipedia ingestion to add data")
            print("   2. Run this test again")
        
    except Exception as e:
        print("\n" + "=" * 70)
        print(f" ERROR: {str(e)}")
        print("=" * 70)
        print("\n Make sure:")
        print("   1. Database is initialized")
        print("   2. Pinecone index exists")
        print("   3. Wikipedia data has been ingested")