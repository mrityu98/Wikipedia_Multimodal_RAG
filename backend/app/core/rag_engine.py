"""
RAG Engine - Orchestrates the complete RAG pipeline

This is THE HEART of our RAG system!!!
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
import time

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from backend.app.config import settings
from backend.app.core.retriever import Retriever
from backend.app.core.generator import Generator
from backend.app.models.database import DatabaseManager
from backend.app.models.schemas import QueryRequest, QueryResponse, RetrievedChunk

# RAG ENGINE CLASS

class RAGEngine:
    """
    Main RAG orchestrator that coordinates retrieval and generation.

    """
    
    def __init__(self):
        """Initialize the RAG engine with all required components."""
        print(" Initializing RAG Engine...")
        
        # Core components
        self.retriever = Retriever()
        self.generator = Generator()
        self.db_manager = DatabaseManager(settings.database_url)
        
        print("RAG Engine initialized!")
        print(f"   Retriever: Ready")
        print(f"   Generator: Ready")
        print(f"   Database: Connected")
    
    
    def query(
        self,
        query: str,
        top_k: int = 5,
        include_images: bool = True,
        include_tables: bool = True,
        min_similarity: float = 0.0
    ) -> Dict[str, Any]:
        """
        Main RAG query function - THE CORE OF THE SYSTEM!
        
        Takes a question, retrieves context, generates answer,
        returns complete multimodal response.
        
        Returns:
            Dict with:
                - query: Original question
                - answer: GPT-generated answer
                - retrieved_chunks: Chunks used for context
                - images: Relevant images
                - tables: Relevant tables
                - metadata: Processing stats

        """
        start_time = time.time()
        
        print("\n" + "="*70)
        print(f" RAG QUERY: {query}")
        print("="*70)
        
        try:
            # Step 1: RETRIEVE relevant content
            print("\n STEP 1: RETRIEVAL")
            print("-" * 70)
            
            multimodal_data = self.retriever.retrieve_multimodal(
                query=query,
                top_k=top_k,
                include_images=include_images,
                include_tables=include_tables
            )
            
            chunks = multimodal_data['chunks']
            images = multimodal_data['images']
            tables = multimodal_data['tables']
            
            # Filter by minimum similarity
            if min_similarity > 0:
                chunks = [
                    c for c in chunks 
                    if c['similarity_score'] >= min_similarity
                ]
            
            print(f"  Retrieved:")
            print(f"      • {len(chunks)} text chunks")
            print(f"      • {len(images)} images")
            print(f"      • {len(tables)} tables")
            
            # Check if we have any content
            if not chunks:
                return self._create_no_results_response(query, start_time)
            
            # Step 2: GENERATE answer
            print("\n STEP 2: GENERATION")
            print("-" * 70)
            
            generation_result = self.generator.generate_with_multimodal(
                query=query,
                chunks=chunks,
                images=images,
                tables=tables
            )
            
            print(f"   Answer generated")
            print(f"      • Tokens used: {generation_result['metadata']['tokens_used']}")
            print(f"      • Sources: {len(generation_result['sources'])}")
            
            # Step 3: PACKAGE response
            print("\n STEP 3: PACKAGING RESPONSE")
            print("-" * 70)
            
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            
            # Format retrieved chunks for response
            retrieved_chunks = [
                {
                    'chunk_id': chunk['chunk_id'],
                    'document_id': chunk['document_id'],
                    'document_title': chunk['document_title'],
                    'source_url': chunk['source_url'],
                    'chunk_text': chunk['chunk_text'],
                    'similarity_score': chunk['similarity_score']
                }
                for chunk in chunks
            ]
            
            # Build complete response
            response = {
                'query': query,
                'answer': generation_result['answer'],
                'retrieved_chunks': retrieved_chunks,
                'images': generation_result['images'],
                'tables': generation_result['tables'],
                'metadata': {
                    'model': generation_result['metadata']['model'],
                    'tokens_used': generation_result['metadata']['tokens_used'],
                    'latency_ms': latency_ms,
                    'num_chunks_used': len(chunks),
                    'num_images': len(images),
                    'num_tables': len(tables),
                    'sources': generation_result['sources'],
                    'timestamp': datetime.utcnow().isoformat()
                }
            }
            
            print(f"    Response ready")
            print(f"      • Latency: {latency_ms}ms")
            print(f"      • Answer length: {len(response['answer'])} chars")
            
            print("\n" + "="*70)
            print(" RAG QUERY COMPLETED SUCCESSFULLY!")
            print("="*70 + "\n")
            
            return response
            
        except Exception as e:
            print(f"\n ERROR in RAG query: {str(e)}")
            raise
    
    
    def query_with_schema(self, request: QueryRequest) -> QueryResponse:
        """
        Query using Pydantic schemas (for FastAPI endpoints).
        
        Takes QueryRequest schema, returns QueryResponse schema.
        This is what FastAPI endpoints will use.

        """
        # Call main query method
        result = self.query(
            query=request.query,
            top_k=request.top_k,
            include_images=request.include_images,
            include_tables=request.include_tables
        )
        
        # Convert to Pydantic schema
        retrieved_chunks = [
            RetrievedChunk(**chunk)
            for chunk in result['retrieved_chunks']
        ]
        
        response = QueryResponse(
            query=result['query'],
            answer=result['answer'],
            retrieved_chunks=retrieved_chunks,
            images=result['images'],
            tables=result['tables'],
            metadata=result['metadata']
        )
        
        return response
    
    
    def _create_no_results_response(
        self,
        query: str,
        start_time: float
    ) -> Dict[str, Any]:
        """
        Create response when no relevant content is found.
        """
        end_time = time.time()
        latency_ms = int((end_time - start_time) * 1000)
        
        print("  No relevant content found")
        
        no_results_answer = (
            f"I apologize, but I couldn't find any relevant information "
            f"about '{query}' in my knowledge base. "
            f"This could mean:\n\n"
            f"1. The topic hasn't been ingested yet\n"
            f"2. The question is too specific or ambiguous\n"
            f"3. The content doesn't exist in Wikipedia\n\n"
            f"Try:\n"
            f"• Rephrasing your question\n"
            f"• Using more general terms\n"
            f"• Checking if the topic exists on Wikipedia"
        )
        
        return {
            'query': query,
            'answer': no_results_answer,
            'retrieved_chunks': [],
            'images': [],
            'tables': [],
            'metadata': {
                'model': settings.llm_model,
                'tokens_used': 0,
                'latency_ms': latency_ms,
                'num_chunks_used': 0,
                'num_images': 0,
                'num_tables': 0,
                'sources': [],
                'timestamp': datetime.utcnow().isoformat(),
                'status': 'no_results'
            }
        }
    
    
    def get_system_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the RAG system.
        
        SYSTEM HEALTH CHECK
        
        Useful for monitoring and debugging.
        
        Returns:
            Dict with system statistics
        """
        from backend.app.models.database import Document, Chunk, Image, Table
        
        session = self.db_manager.get_session()
        
        try:
            stats = {
                'total_documents': session.query(Document).count(),
                'total_chunks': session.query(Chunk).count(),
                'total_images': session.query(Image).count(),
                'total_tables': session.query(Table).count(),
                'database_url': settings.database_url,
                'pinecone_index': settings.pinecone_index_name,
                'embedding_model': settings.embedding_model,
                'llm_model': settings.llm_model
            }
            
            return stats
            
        finally:
            session.close()

# HELPER FUNCTIONS

def create_rag_engine() -> RAGEngine:
    """
    Factory function to create a RAG engine instance.

    """
    return RAGEngine()

# TESTING AND EXAMPLES

if __name__ == "__main__":
    """
    Test the RAG engine

    """
    print("=" * 70)
    print(" TESTING RAG ENGINE")
    print("=" * 70)
    
    try:
        # Initialize engine
        print("\n1️  Initializing RAG Engine...")
        engine = RAGEngine()
        
        # Get system stats
        print("\n2️  Getting system statistics...")
        stats = engine.get_system_stats()
        print(f"\n  System Stats:")
        print(f"   • Documents: {stats['total_documents']}")
        print(f"   • Chunks: {stats['total_chunks']}")
        print(f"   • Images: {stats['total_images']}")
        print(f"   • Tables: {stats['total_tables']}")
        print(f"   • Database: {stats['database_url']}")
        print(f"   • Pinecone Index: {stats['pinecone_index']}")
        
        if stats['total_chunks'] == 0:
            print("\n   No data in database!")
            print("   Run Wikipedia ingestion first to add data.")
            print("\n" + "=" * 70)
            print(" RAG ENGINE INITIALIZED (but no data yet)")
            print("=" * 70)
            exit(0)
        
        # Test query
        test_query = "What is Python programming?"
        print(f"\n3️  Testing query: '{test_query}'")
        
        result = engine.query(
            query=test_query,
            top_k=3,
            include_images=True,
            include_tables=True
        )
        
        # Display results
        print("\n" + "=" * 70)
        print(" QUERY RESULTS")
        print("=" * 70)
        
        print(f"\n Query: {result['query']}")
        
        print(f"\n Answer:")
        print("-" * 70)
        print(result['answer'])
        print("-" * 70)
        
        print(f"\n Retrieved Chunks: {len(result['retrieved_chunks'])}")
        for i, chunk in enumerate(result['retrieved_chunks'][:3], 1):
            print(f"\n   Chunk {i}:")
            print(f"   • Score: {chunk['similarity_score']:.4f}")
            print(f"   • Source: {chunk['document_title']}")
            print(f"   • Preview: {chunk['chunk_text'][:150]}...")
        
        print(f"\n  Images: {len(result['images'])}")
        for i, img in enumerate(result['images'][:3], 1):
            print(f"   {i}. {img.get('caption', 'No caption')}")
        
        print(f"\n Tables: {len(result['tables'])}")
        for i, tbl in enumerate(result['tables'][:3], 1):
            print(f"   {i}. {tbl.get('caption', 'No caption')}")
        
        print(f"\n Metadata:")
        print(f"   • Model: {result['metadata']['model']}")
        print(f"   • Tokens: {result['metadata']['tokens_used']}")
        print(f"   • Latency: {result['metadata']['latency_ms']}ms")
        print(f"   • Sources: {', '.join(result['metadata']['sources'][:3])}")
        
        print("\n" + "=" * 70)
        print(" RAG ENGINE TEST COMPLETED!")
        print("=" * 70)
        
        print("\n Next steps:")
        print("   1. Test with different queries")
        print("   2. Integrate with FastAPI endpoints")
        print("   3. Connect to Streamlit frontend")
        
    except Exception as e:
        print("\n" + "=" * 70)
        print(f" ERROR: {str(e)}")
        print("=" * 70)
        print("\n Make sure:")
        print("   1. Database is initialized")
        print("   2. Pinecone index exists")
        print("   3. Wikipedia data has been ingested")
        print("   4. All API keys are set in .env")
        import traceback
        traceback.print_exc()