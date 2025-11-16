"""
FastAPI Backend - Main Application
"""

import sys
from pathlib import Path

# Add project root to path
backend_path = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(backend_path))

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List, Dict, Any, Optional
from datetime import datetime
from sqlalchemy import text
import traceback

# Import our components
from backend.app.config import settings
from backend.app.core.rag_engine import RAGEngine, create_rag_engine
from backend.app.models.database import DatabaseManager, Document, Table, Image, Chunk
from backend.app.models.schemas import (
    QueryRequest,
    QueryResponse,
    DocumentResponse,
    HealthCheck,
    WikipediaIngestionRequest
  
)

# GLOBAL INSTANCES

# Initialize RAG engine 
rag_engine: Optional[RAGEngine] = None
db_manager: Optional[DatabaseManager] = None


def get_rag_engine() -> RAGEngine:
    """Get or create RAG engine instance"""
    global rag_engine
    if rag_engine is None:
        rag_engine = create_rag_engine()
    return rag_engine


def get_db_manager() -> DatabaseManager:
    """Get or create database manager instance"""
    global db_manager
    if db_manager is None:
        db_manager = DatabaseManager(settings.database_url)
    return db_manager


# LIFESPAN CONTEXT MANAGER

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    Replaces the deprecated @app.on_event decorators.
    """
    # STARTUP
    print("=" * 80)
    print("🚀 STARTING FASTAPI APPLICATION")
    print("=" * 80)
    print(f"   App Name: {settings.app_name}")
    print(f"   Version: {settings.app_version}")
    print(f"   Host: {settings.backend_host}:{settings.backend_port}")
    print(f"   Docs: http://{settings.backend_host}:{settings.backend_port}/docs")
    print("=" * 80)
    
    # Initialize components
    try:
        print("\n🔧 Initializing RAG Engine...")
        get_rag_engine()
        print(" RAG Engine ready!")
        
        print("\n🔧 Initializing Database...")
        get_db_manager()
        print(" Database ready!")
        
        print("\n" + "=" * 80)
        print(" APPLICATION STARTED SUCCESSFULLY!")
        print("=" * 80 + "\n")
        
    except Exception as e:
        print(f"\n STARTUP ERROR: {str(e)}")
        traceback.print_exc()
    
    yield  # Application runs here
    
    # SHUTDOWN
    print("\n" + "=" * 80)
    print(" SHUTTING DOWN FASTAPI APPLICATION")
    print("=" * 80)


# FASTAPI APPLICATION SETUP

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Multimodal RAG System API - Query Wikipedia with text, images, and tables",
    docs_url="/docs",  # Swagger UI
    redoc_url="/redoc",  # ReDoc UI
    lifespan=lifespan  # Use lifespan context manager
)

# CORS CONFIGURATION

# Allow Streamlit frontend to access API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",  # Streamlit default
        "http://localhost:3000",  # React (if needed)
        f"http://localhost:{settings.streamlit_port}",
        "*"  # For development - REMOVE in production!
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API ENDPOINTS

# HEALTH CHECK

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint - API information"""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
        "health": "/api/health"
    }


@app.get("/api/health", response_model=HealthCheck, tags=["Health"])
async def health_check():
    """
    Check system health status.
    
    Returns:
        HealthCheck with status of all components
    """
    # Check database
    db_status = "connected"
    try:
        db = get_db_manager()
        session = db.get_session()
        session.execute(text("SELECT 1"))
        session.close()
    except Exception as e:
        db_status = f"error: {str(e)}"
    
    # Check Pinecone (basic check)
    pinecone_status = "connected" if settings.pinecone_api_key else "not_configured"
    
    # Check OpenAI
    openai_status = "connected" if settings.openai_api_key else "not_configured"
    
    # Overall status
    overall_status = "healthy" if all([
        db_status == "connected",
        pinecone_status == "connected",
        openai_status == "connected"
    ]) else "unhealthy"
    
    return HealthCheck(
        status=overall_status,
        version=settings.app_version,
        database=db_status,
        pinecone=pinecone_status,
        openai=openai_status,
        timestamp=datetime.utcnow()
    )

# QUERY ENDPOINT (MAIN RAG)

@app.post("/api/query", response_model=QueryResponse, tags=["RAG"])
async def query_rag(request: QueryRequest):
    """
    Main RAG query endpoint - Ask questions and get multimodal answers!
    
    This is THE CORE ENDPOINT of the system.
    """
    try:
        print(f"\n{'='*80}")
        print(f" NEW QUERY: {request.query}")
        print(f"{'='*80}")
        
        # Get RAG engine
        engine = get_rag_engine()
        
        # Process query
        response = engine.query_with_schema(request)
        
        print(f" Query completed successfully!") 
        print(f"   Answer length: {len(response.answer)} chars")
        print(f"   Chunks used: {len(response.retrieved_chunks)}")
        print(f"   Images: {len(response.images)}")
        print(f"   Tables: {len(response.tables)}")
        print(f"{'='*80}\n")
        
        return response
        
    except Exception as e:
        print(f" Query error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )

# DOCUMENT MANAGEMENT

@app.get("/api/documents", response_model=List[DocumentResponse], tags=["Documents"])
async def list_documents(
    limit: int = 10,
    offset: int = 0
):
    """
    List all documents in the database.

    """
    try:
        db = get_db_manager()
        session = db.get_session()
        
        # Query documents
        documents = session.query(Document).offset(offset).limit(limit).all()
        
        # Convert to response schema
         
        # Convert to response schema manually to avoid metadata conflict
        response = []
        for doc in documents:
            doc_dict = {
                "id": doc.id,
                "title": doc.title,
                "source_url": doc.source_url,
                "content_type": doc.content_type,
                "extra_metadata": doc.extra_metadata,  # Use extra_metadata instead
                "created_at": doc.created_at,
                "updated_at": doc.updated_at
            }
            response.append(DocumentResponse(**doc_dict))
        
        session.close()
        
        return response
        
    except Exception as e:
        print(f" Error listing documents: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error listing documents: {str(e)}"
        )


@app.get("/api/documents/{document_id}", response_model=DocumentResponse, tags=["Documents"])
async def get_document(document_id: int):
    """
    Get a specific document by ID.
    
    """
    try:
        db = get_db_manager()
        session = db.get_session()
        
        document = session.query(Document).filter(Document.id == document_id).first()
        
        if not document:
            session.close()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document with ID {document_id} not found"
            )
        
         # Convert manually to avoid metadata conflict
        doc_dict = {
            "id": document.id,
            "title": document.title,
            "source_url": document.source_url,
            "content_type": document.content_type,
            "extra_metadata": document.extra_metadata,
            "created_at": document.created_at,
            "updated_at": document.updated_at
        }
        response = DocumentResponse(**doc_dict)

        session.close()
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        print(f" Error getting document: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting document: {str(e)}"
        )


@app.get("/api/documents/{document_id}/images", tags=["Documents"])
async def get_document_images(document_id: int):
    """
    Get all images for a specific document.
    
    """
    try:
        db = get_db_manager()
        session = db.get_session()
        
        images = session.query(Image).filter(Image.document_id == document_id).all()
        
        result = [
            {
                "id": img.id,
                "image_url": img.image_url,
                "local_path": img.local_path,
                "caption": img.caption,
                "width": img.width,
                "height": img.height
            }
            for img in images
        ]
        
        session.close()
        return result
        
    except Exception as e:
        print(f" Error getting images: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting images: {str(e)}"
        )


@app.get("/api/documents/{document_id}/tables", tags=["Documents"])
async def get_document_tables(document_id: int):
    """
    Get all tables for a specific document.
    """
    try:
        db = get_db_manager()
        session = db.get_session()
        
        tables = session.query(Table).filter(Table.document_id == document_id).all()
        
        result = [
            {
                "id": tbl.id,
                "caption": tbl.caption,
                "table_data": tbl.table_data,
                "num_rows": tbl.num_rows,
                "num_columns": tbl.num_columns
            }
            for tbl in tables
        ]
        
        session.close()
        return result
        
    except Exception as e:
        print(f" Error getting tables: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting tables: {str(e)}"
        )

# STATISTICS

@app.get("/api/stats", tags=["Statistics"])
async def get_system_stats():
    """
    Get system statistics.
    """
    try:
        engine = get_rag_engine()
        stats = engine.get_system_stats()
        
        return {
            "total_documents": stats.get('total_documents', 0),
            "total_chunks": stats.get('total_chunks', 0),
            "total_images": stats.get('total_images', 0),
            "total_tables": stats.get('total_tables', 0),
            "database_url": stats.get('database_url', ''),
            "pinecone_index": stats.get('pinecone_index', ''),
            "embedding_model": stats.get('embedding_model', ''),
            "llm_model": stats.get('llm_model', '')
        }
        
    except Exception as e:
        print(f" Error getting stats: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting stats: {str(e)}"
        )

# INGESTION (OPTIONAL - FOR ADMIN USE)

@app.post("/api/ingest/wikipedia", tags=["Ingestion"])
async def ingest_wikipedia_article(
    request: WikipediaIngestionRequest,
    background_tasks: BackgroundTasks
):
    """
    Trigger Wikipedia article ingestion (runs in background).
    """
    try:
        # This would run ingestion in background
        # For now, return acknowledgment
        
        job_id = f"job_{datetime.utcnow().timestamp()}"
        
        # TODO: Add background task for ingestion
        # background_tasks.add_task(run_ingestion, request.topic)
        
        return {
            "job_id": job_id,
            "status": "queued",
            "topic": request.topic,
            "message": "Ingestion job queued. Use scripts/ingest_wikipedia.py for now."
        }
        
    except Exception as e:
        print(f" Error queuing ingestion: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error queuing ingestion: {str(e)}"
        )

# ERROR HANDLERS

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    print(f" Unhandled exception: {str(exc)}")
    traceback.print_exc()
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "Internal server error",
            "error": str(exc)
        }
    )

# RUN APPLICATION

if __name__ == "__main__":
    """
    Run the FastAPI application
    
    """
    import uvicorn
    
    print(f"""
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║                                                                              ║
    ║                   🚀 MULTIMODAL RAG API SERVER                               ║
    ║                                                                              ║
    ║   API Documentation:  http://localhost:{settings.backend_port}/docs                        ║
    ║   ReDoc:             http://localhost:{settings.backend_port}/redoc                       ║
    ║   Health Check:      http://localhost:{settings.backend_port}/api/health                  ║
    ║                                                                              ║
    ║   Ready to serve RAG queries with multimodal responses!                     ║
    ║                                                                              ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=True,  
        log_level="info"
    )