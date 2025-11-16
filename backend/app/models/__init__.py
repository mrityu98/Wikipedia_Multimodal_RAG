from .database import (
    Base,
    Document,
    Chunk,
    Image,
    Table,
    DatabaseManager
)

# Import API schemas (Pydantic)
from .schemas import (
    # Document schemas
    DocumentBase,
    DocumentCreate,
    DocumentResponse,
    DocumentDetailResponse,
    
    # Chunk schemas
    ChunkBase,
    ChunkCreate,
    ChunkResponse,
    
    # Image schemas
    ImageBase,
    ImageCreate,
    ImageResponse,
    
    # Table schemas
    TableBase,
    TableCreate,
    TableResponse,
    
    # Query schemas
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    
    # Ingestion schemas
    WikipediaIngestionRequest,
    IngestionStatus,
    
    # Health check
    HealthCheck
)

# Define what's available when someone does "from models import *"
__all__ = [
    # Database models
    "Base",
    "Document",
    "Chunk",
    "Image",
    "Table",
    "DatabaseManager",
    
    # Base schemas
    "DocumentBase",
    "ChunkBase",
    "ImageBase",
    "TableBase",
    
    # Create schemas
    "DocumentCreate",
    "ChunkCreate",
    "ImageCreate",
    "TableCreate",
    
    # Response schemas
    "DocumentResponse",
    "DocumentDetailResponse",
    "ChunkResponse",
    "ImageResponse",
    "TableResponse",
    
    # Query schemas
    "QueryRequest",
    "QueryResponse",
    "RetrievedChunk",
    
    # Ingestion schemas
    "WikipediaIngestionRequest",
    "IngestionStatus",
    
    # Health check
    "HealthCheck",
]

# Package metadata
__version__ = "1.0.0"
__author__ = "Mrityunjay Kumar Chauhan"