"""
Complete Wikipedia article ingestion with multimodal support:
1. Fetch Wikipedia articles
2. Extract text, images, and tables
3. Chunk text using OUR text_processing utilities (not LangChain)
4. Generate embeddings
5. Store in SQLite database
6. Upload vectors to Pinecone

"""

import sys
from pathlib import Path

# Add project root to Python path
backend_path = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(backend_path))

import time
import argparse
from typing import List, Dict, Any
from datetime import datetime,timezone
from langchain_community.document_loaders import WikipediaLoader
from dotenv import load_dotenv

# Now import from app (since backend is in path)
from backend.app.config import settings
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.vector_store_service import VectorStoreService
from backend.app.models.database import DatabaseManager, Document, Chunk

from backend.app.utils.text_processing import (
    smart_chunk_text,
    clean_text,
    remove_citations,
    remove_urls,
    count_tokens,
    is_valid_chunk,
    split_text_into_chunks
)



load_dotenv()      # Load environment variables

# Default values come from settings (which reads from .env)

DEFAULT_CHUNK_SIZE = settings.chunk_size  # 400 from .env
DEFAULT_CHUNK_OVERLAP = settings.chunk_overlap  # 30 from .env
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds

# MAIN INGESTION FUNCTION

def ingest_wikipedia_article(
    topic: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    include_images: bool = True,
    include_tables: bool = True,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Ingest a Wikipedia article with full multimodal support.
    
    INGESTION PIPELINE:
    1. Fetch Wikipedia article (via LangChain)
    2. Preprocess text (clean, remove citations, URLs)
    3. Create Document record in SQLite
    4. Chunk text using OUR smart_chunk_text()
    5. Generate embeddings for each chunk
    6. Save chunks to SQLite with proper IDs
    7. Upload vectors to Pinecone with chunk_id metadata
    8. Extract and save images (optional)
    9. Extract and save tables (optional)
    
    Args:
        topic: Wikipedia search query (e.g., "ICC Champions Trophy 2025")
        chunk_size: Characters per chunk (default: 500)
        chunk_overlap: Overlap between chunks (default: 50)
        include_images: Extract and save images (default: True)
        include_tables: Extract and save tables (default: True)
        verbose: Print detailed progress (default: True)
    
    """
    start_time = time.time()
    
    if verbose:
        print("=" * 80)
        print(f" INGESTING: {topic}")
        print("=" * 80)
    
    # Initialize services
    if verbose:
        print("\n Initializing services...")
    
    embedding_service = EmbeddingService()
    vector_store = VectorStoreService()
    db_manager = DatabaseManager(settings.database_url)
    text_processor = TextProcessor()
    
    # Import image/table utilities
    image_downloader = None
    
    if include_images:
        try:
            from backend.app.utils.image_processing import download_image
            image_downloader = download_image
        except ImportError:
            if verbose:
                print("  Image processing utilities not available")
            include_images = False
    
    if include_tables:
        try:
            from  backend.app.utils.table_processing import extract_tables_from_html
            
        except ImportError:
            if verbose:
                print("  Table extraction utilities not available")
            include_tables = False
    
    session = db_manager.get_session()
    
    try:
        # STEP 1: FETCH WIKIPEDIA ARTICLE
        if verbose:
            print("\n" + "="*80)
            print("STEP 1: FETCHING WIKIPEDIA ARTICLE")
            print("="*80)
            print(f"   Searching Wikipedia for: '{topic}'")
        
        # Use LangChain's WikipediaLoader for fetching
        loader = WikipediaLoader(
            query=topic,
            load_max_docs=settings.max_docs,
            doc_content_chars_max=settings.max_chars_content
        )
        
        fetch_start = time.time()
        docs = loader.load()
        fetch_time = time.time() - fetch_start
        
        if not docs or len(docs) == 0:
            if verbose:
                print(f"  No Wikipedia article found for '{topic}'")
            return {
                "status": "failed",
                "error": "Article not found",
                "topic": topic
            }
        
        wiki_doc = docs[0]
        article_title = wiki_doc.metadata.get('title', topic)
        article_url = wiki_doc.metadata.get('source', f'https://en.wikipedia.org/wiki/{topic.replace(" ", "_")}')
        raw_text = wiki_doc.page_content
        
        if verbose:
            print(f"   Fetched in {fetch_time:.2f}s")
            print(f"   Title: {article_title}")
            print(f"   URL: {article_url}")
            print(f"   Raw content: {len(raw_text):,} characters")
        
        # STEP 2: PREPROCESS TEXT (Using OUR utilities!)
        if verbose:
            print("\n" + "="*80)
            print("STEP 2: PREPROCESSING TEXT")
            print("="*80)
            print("    Cleaning text...")
            print("   • Removing Wikipedia citations [1], [2], etc.")
            print("   • Removing URLs")
            print("   • Normalizing whitespace")
        
        preprocessed_text = text_processor.preprocess_text(raw_text)
        
        if verbose:
            print(f"    Preprocessed")
            print(f"    Cleaned content: {len(preprocessed_text):,} characters")
            print(f"    Words: {len(preprocessed_text.split()):,}")
            print(f"    Tokens: ~{count_tokens(preprocessed_text):,}")
        
       
        # STEP 3: CHECK IF ALREADY EXISTS
        if verbose:
            print("\n" + "="*80)
            print("STEP 3: CHECKING FOR DUPLICATES")
            print("="*80)
        
        existing_doc = session.query(Document).filter(
            Document.source_url == article_url
        ).first()
        
        if existing_doc:
            if verbose:
                print(f"   Document already exists!")
                print(f"   Existing ID: {existing_doc.id}")
                print(f"   Created: {existing_doc.created_at}")
                print(f"   Skipping to avoid duplicates")
            
            return {
                "status": "skipped",
                "reason": "already_exists",
                "document_id": existing_doc.id,
                "title": existing_doc.title
            }
        
        # STEP 4: CREATE DOCUMENT RECORD
        if verbose:
            print("\n" + "="*80)
            print("STEP 4: CREATING DOCUMENT RECORD")
            print("="*80)
        
        document = Document(
            title=article_title,
            source_url=article_url,
            content_type="article",
            extra_metadata={
                "summary": wiki_doc.metadata.get('summary', ''),
                "word_count": len(preprocessed_text.split()),
                "char_count": len(preprocessed_text),
                "token_count": count_tokens(preprocessed_text),
                "ingestion_date": datetime.now(timezone.utc).isoformat(),
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "preprocessing": "citations_removed, urls_removed, text_cleaned"
            }
        )
        
        session.add(document)
        session.commit()
        session.refresh(document)
        
        if verbose:
            print(f"   Document created")
            print(f"   Database ID: {document.id}")
            print(f"   Title: {document.title}")
        
   
        # STEP 5: CHUNK TEXT (Using OUR smart_chunk_text!)
        if verbose:
            print("\n" + "="*80)
            print("STEP 5: CHUNKING TEXT (Using text_processing.py)")
            print("="*80)
            print(f"    Chunk size: {chunk_size} characters")
            print(f"    Chunk overlap: {chunk_overlap} characters")
            print(f"    Using smart_chunk_text() with metadata")
        
     
        
        # Split text into chunks
        text_chunks=split_text_into_chunks(preprocessed_text)
        
        
        # Create metadata for each chunk
        chunks_with_metadata = []
        for idx, chunk_text in enumerate(text_chunks):
            chunks_with_metadata.append({
                'chunk_text': chunk_text,
                'chunk_index': idx,
                'token_count': count_tokens(chunk_text),
                'char_count': len(chunk_text)
            })
        # Filter out invalid chunks (too short, empty, etc.)
        valid_chunks = [
            chunk for chunk in chunks_with_metadata 
            if is_valid_chunk(chunk['chunk_text'], min_length=settings.min_chunk_size)
        ]
        
        if verbose:
            print(f"  Created {len(valid_chunks)} chunks")
            if len(valid_chunks) > 0:
                avg_chars = sum(c['char_count'] for c in valid_chunks) / len(valid_chunks)
                avg_tokens = sum(c['token_count'] for c in valid_chunks) / len(valid_chunks)
                print(f"  Average chunk: {avg_chars:.0f} chars, {avg_tokens:.0f} tokens")
        
       
        # STEP 6: CREATE EMBEDDINGS AND SAVE CHUNKS
        if verbose:
            print("\n" + "="*80)
            print("STEP 6: GENERATING EMBEDDINGS & SAVING CHUNKS")
            print("="*80)
        
        vectors_to_upsert = []
        chunk_records = []
        
        for chunk_data in valid_chunks:
            chunk_text = chunk_data['chunk_text']
            chunk_index = chunk_data['chunk_index']
            
            if verbose:
                print(f"  Processing chunk {chunk_index + 1}/{len(valid_chunks)}...", end='\r')
            
            # Create Chunk record in database
            chunk = Chunk(
                document_id=document.id,
                chunk_text=chunk_text,
                chunk_index=chunk_index,
                token_count=chunk_data['token_count'],
                embedding_dimension=settings.embedding_dimension
            )
            
            session.add(chunk)
            session.flush()  # Get auto-generated ID
            
            # Set vector_id after we have the database ID
            chunk.vector_id = f"chunk_{chunk.id}"
            chunk_records.append(chunk)
            
            # Generate embedding using OpenAI
            embedding = embedding_service.create_embedding(chunk_text)
            
            # Prepare vector for Pinecone

            vectors_to_upsert.append((
                f"chunk_{chunk.id}",  # Pinecone vector ID
                embedding,            # 1536-dimensional vector
                {
                    "chunk_id": chunk.id,           
                    "document_id": document.id,     
                    "chunk_index": chunk_index,    
                    "text": chunk_text[:settings.pinecone_metadata_limit],       
                    "document_title": article_title[:settings.pinecone_doc_title_metadata_limit], 
                    "token_count": chunk_data['token_count']
                }
            ))
        
        # Commit all chunks to database
        session.commit()
        
        if verbose:
            print(f"\n Saved {len(chunk_records)} chunks to database")
        
        # STEP 7: UPLOAD VECTORS TO PINECONE
        if verbose:
            print("\n" + "="*80)
            print("STEP 7: UPLOADING VECTORS TO PINECONE")
            print("="*80)
        
        upload_result = vector_store.upsert_vectors(
            vectors=vectors_to_upsert,
            batch_size=settings.pinecone_upsert_batch_size,
            show_progress=verbose
        )
        
        if verbose:
            print(f"  Uploaded {upload_result['upserted_count']} vectors")
        
        # STEP 8: EXTRACT AND SAVE IMAGES (OPTIONAL)
        images_saved = 0
        if include_images and image_downloader:
            if verbose:
                print("\n" + "="*80)
                print("STEP 8: EXTRACTING IMAGES")
                print("="*80)
            
        try:
            from backend.app.utils.image_processing import extract_wikipedia_images
        
            images_saved = extract_wikipedia_images(
            article_url=article_url,
            document_id=document.id,
            session=session,
            max_images=10,
            verbose=verbose
        )
        
        except Exception as e:
            if verbose:
             print(f"   Image extraction failed: {str(e)}")
             print(f"   Continuing without images...")
        
        # STEP 9: EXTRACT AND SAVE TABLES (OPTIONAL)
        tables_saved = 0
        if include_tables:
            try:
                from backend.app.utils.table_processing import extract_and_save_tables
                
                tables_saved = extract_and_save_tables(
                    session=session,
                    document=document,
                    article_url=article_url,
                    verbose=verbose
                )
            except Exception as e:
                if verbose:
                    print(f"  Table extraction failed: {str(e)}")
                    import traceback
                    traceback.print_exc()
            
            
        
        
        
        end_time = time.time()
        total_time = end_time - start_time

        # FINAL SUMMARY
        summary = {
            "status": "success",
            "document_id": document.id,
            "title": article_title,
            "source_url": article_url,
            "chunks_created": len(chunk_records),
            "vectors_uploaded": upload_result['upserted_count'],
            "images_saved": images_saved,
            "tables_saved": tables_saved,
            "total_time_seconds": round(total_time, 2),
            "preprocessing": {
                "raw_chars": len(raw_text),
                "cleaned_chars": len(preprocessed_text),
                "removed_chars": len(raw_text) - len(preprocessed_text)
            }
        }
        
        if verbose:
            print("\n" + "="*80)
            print(" INGESTION COMPLETED SUCCESSFULLY!")
            print("="*80)
            print("\n Summary:")
            print(f"   • Document ID: {summary['document_id']}")
            print(f"   • Title: {summary['title']}")
            print(f"   • Chunks: {summary['chunks_created']}")
            print(f"   • Vectors: {summary['vectors_uploaded']}")
            print(f"   • Images: {summary['images_saved']}")
            print(f"   • Tables: {summary['tables_saved']}")
            print(f"   • Total Time: {summary['total_time_seconds']}s")
            print(f"   • Preprocessing: Removed {summary['preprocessing']['removed_chars']:,} chars")
            print()
        
        return summary
        
    except Exception as e:
        if verbose:
            print(f"\n ERROR during ingestion: {str(e)}")
        session.rollback()
        
        import traceback
        traceback.print_exc()
        
        return {
            "status": "failed",
            "error": str(e),
            "topic": topic
        }
        
    finally:
        session.close()

# TEXT PREPROCESSING 

class TextProcessor:
    """
    Wrapper for text processing utilities.
    Uses functions from backend.app.utils.text_processing
    """
    
    @staticmethod
    def preprocess_text(text: str) -> str:
        """
        Clean and preprocess Wikipedia text.
        
        Steps:
        1. Remove citations [1], [2], [citation needed]
        2. Remove URLs
        3. Clean whitespace and special characters
        """
        # Remove Wikipedia citations
        text = remove_citations(text)
        
        # Remove URLs
        text = remove_urls(text)
        
        # Clean text (normalize whitespace, remove special chars)
        text = clean_text(text)
        
        return text
    
    @staticmethod
    def chunk_text(
        text: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    ) -> List[Dict[str, Any]]:
        """
        Chunk text using our smart_chunk_text function.
        
        Returns list of dicts with:
        - chunk_text: The actual text
        - chunk_index: Position in document
        - token_count: Number of tokens
        - char_count: Number of characters
        """
        return smart_chunk_text(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

# BATCH INGESTION

def ingest_multiple_topics(
    topics: List[str],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    include_images: bool = True,
    include_tables: bool = True,
    delay_between: int = 2
) -> Dict[str, Any]:
    """
    Ingest multiple Wikipedia topics in batch.
    
    Args:
        topics: List of Wikipedia topics to ingest
        chunk_size: Characters per chunk
        chunk_overlap: Overlap between chunks
        include_images: Extract images
        include_tables: Extract tables
        delay_between: Seconds to wait between requests
    
    Returns:
        Dict with batch statistics
    """
    print("=" * 80)
    print(f"BATCH INGESTION: {len(topics)} TOPICS")
    print("=" * 80)
    
    results = []
    successful = 0
    failed = 0
    skipped = 0
    
    for i, topic in enumerate(topics, 1):
        print(f"\n{'='*80}")
        print(f"[{i}/{len(topics)}] Processing: {topic}")
        print(f"{'='*80}")
        
        try:
            result = ingest_wikipedia_article(
                topic=topic,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                include_images=include_images,
                include_tables=include_tables,
                verbose=True
            )
            
            if result['status'] == 'success':
                successful += 1
            elif result['status'] == 'skipped':
                skipped += 1
            else:
                failed += 1
            
            results.append(result)
            
        except Exception as e:
            print(f" Failed to ingest '{topic}': {str(e)}")
            failed += 1
            results.append({
                "status": "failed",
                "topic": topic,
                "error": str(e)
            })
        
        # delay
        if i < len(topics):
            print(f"\n Waiting {delay_between} seconds...")
            time.sleep(delay_between)
    
    # Summary
    print("\n" + "="*80)
    print(" BATCH INGESTION COMPLETE")
    print("="*80)
    print(f"    Successful: {successful}")
    print(f"   ⏭  Skipped: {skipped}")
    print(f"    Failed: {failed}")
    print(f"    Total: {len(topics)}")
    print()
    
    return {
        "total": len(topics),
        "successful": successful,
        "skipped": skipped,
        "failed": failed,
        "results": results
    }

# COMMAND LINE INTERFACE

def main():
    """Command line interface."""
    parser = argparse.ArgumentParser(
        description="Ingest Wikipedia articles using text_processing.py utilities"
    )
    
    parser.add_argument(
        "topic",
        type=str,
        help="Wikipedia topic to ingest"
    )
    
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size (default: {DEFAULT_CHUNK_SIZE})"
    )
    
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Chunk overlap (default: {DEFAULT_CHUNK_OVERLAP})"
    )
    
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Skip image extraction"
    )
    
    parser.add_argument(
        "--no-tables",
        action="store_true",
        help="Skip table extraction"
    )
    
    args = parser.parse_args()
    
    result = ingest_wikipedia_article(
        topic=args.topic,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        include_images=not args.no_images,
        include_tables=not args.no_tables,
        verbose=True
    )
    
    exit(0 if result['status'] == 'success' else 1)

# MAIN EXECUTION

if __name__ == "__main__":
    """
    Usage:
        python scripts/ingest_wikipedia.py
        python scripts/ingest_wikipedia.py "Python programming"
        python scripts/ingest_wikipedia.py "Cricket" --chunk-size 600
    """
    
    import sys
    if len(sys.argv) == 1:
        # Default
        print(" Running default ingestion (ICC Champions Trophy 2025)")
        print(" Using text_processing.py utilities for chunking!\n")
        
        result = ingest_wikipedia_article(
            topic="ICC Champions Trophy 2025",
            chunk_size=500,
            chunk_overlap=50,
            include_images=True,
            include_tables=True,
            verbose=True
        )
    else:
        main()