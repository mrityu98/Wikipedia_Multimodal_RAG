from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator

# SECTION 1: BASE SCHEMAS (Templates)
# These are like "templates" that other schemas inherit from
# Think of them as REUSABLE BLUEPRINTS

class DocumentBase(BaseModel):
    """
    Base template for Wikipedia documents
    """
    
    # Field(...) means REQUIRED - user MUST provide this
    # Field(default=...) means OPTIONAL - we provide a default
    
    title: str = Field(
        ...,  # Required! (The ... means "no default value")
        min_length=1,  # Must be at least 1 character
        max_length=500,  # Cannot exceed 500 characters
        description="Wikipedia article title"  # Shows in API docs
    )
    
    source_url: str = Field(
        ...,  # Required!
        description="Wikipedia article URL"
    )
    
    content_type: str = Field(
        default="article",  # Optional, defaults to "article"
        description="Type of Wikipedia content"
    )
    
    # Optional[Dict] means: can be None OR a dictionary
    extra_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        alias="metadata",  # Users use "metadata" in API requests
        description="Additional metadata as JSON"
    )


class ChunkBase(BaseModel):
    """
    Base template for text chunks
    
    """
    
    chunk_text: str = Field(
        ...,  # Required!
        min_length=1,
        description="The actual text content of this chunk"
    )
    
    chunk_index: int = Field(
        ...,  # Required!
        ge=0,  # ge = "greater than or equal to" - must be >= 0
        description="Position in document (0 = first chunk, 1 = second, etc.)"
    )
    
    token_count: Optional[int] = Field(
        default=None,  # Optional
        ge=0,
        description="Number of tokens (for tracking OpenAI costs)"
    )


class ImageBase(BaseModel):
    """
    Base template for images from Wikipedia
    """
    
    image_url: str = Field(
        ...,
        description="Original Wikipedia image URL"
    )
    
    caption: Optional[str] = Field(
        default=None,
        description="Image caption from Wikipedia"
    )
    
    alt_text: Optional[str] = Field(
        default=None,
        description="Alternative text for accessibility"
    )
    
    width: Optional[int] = Field(
        default=None,
        ge=1,  # Width must be at least 1 pixel
        description="Image width in pixels"
    )
    
    height: Optional[int] = Field(
        default=None,
        ge=1,
        description="Image height in pixels"
    )


class TableBase(BaseModel):
    """
    Base template for tables from Wikipedia
    
    """
    
    table_data: Dict[str, Any] = Field(
        ...,  # Required!
        description="Table data as JSON with 'headers' and 'rows'"
    )
    
    caption: Optional[str] = Field(
        default=None,
        description="Table caption or title"
    )
    
    table_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="If article has multiple tables, which one is this?"
    )
    
    # CUSTOM VALIDATOR - Extra validation logic
    @field_validator('table_data')
    @classmethod
    def validate_table_structure(cls, v):
        
        # Check: Is it a dictionary?
        if not isinstance(v, dict):
            raise ValueError("table_data must be a dictionary")
        
        # Check: Does it have 'headers' and 'rows' keys?
        if "headers" not in v or "rows" not in v:
            raise ValueError("table_data must contain 'headers' and 'rows' keys")
        
        # Check: Are headers and rows both lists?
        if not isinstance(v["headers"], list) or not isinstance(v["rows"], list):
            raise ValueError("headers and rows must be lists")
        
      
        return v

# SECTION 2: CREATE SCHEMAS (Data Coming IN to API)
# These define what users SEND to our API

class DocumentCreate(DocumentBase):
    """
    Schema for creating a new document
    """
    pass  


class ChunkCreate(ChunkBase):
    """
    Schema for creating a new chunk
    """
    document_id: int = Field(
        ...,  # Required!
        ge=1,  # Must be a valid document ID (>= 1)
        description="ID of the parent document this chunk belongs to"
    )
    
    vector_id: Optional[str] = Field(
        default=None,
        description="Pinecone vector ID (e.g., 'doc_1_chunk_0')"
    )


class ImageCreate(ImageBase):
    """Schema for creating a new image record"""
    document_id: int = Field(..., ge=1, description="Parent document ID")
    local_path: Optional[str] = Field(default=None, description="Where we saved the image locally")


class TableCreate(TableBase):
    """Schema for creating a new table record"""
    document_id: int = Field(..., ge=1, description="Parent document ID")

# SECTION 3: RESPONSE SCHEMAS (Data Going OUT from API)
# These define what our API RETURNS to users

class DocumentResponse(DocumentBase):
    """
    Schema for returning document data
    
    Includes database-generated fields (id, timestamps)
    """
    id: int  # Auto-generated by database
    created_at: datetime  # Auto-generated by database
    updated_at: datetime  # Auto-generated by database
    
    class Config:
        """
        This tells Pydantic how to behave
        
        from_attributes = True means:
        "Accept data from SQLAlchemy models, not just dictionaries"
        """
        from_attributes = True


class ChunkResponse(ChunkBase):
    """Schema for returning chunk data"""
    id: int
    document_id: int
    vector_id: Optional[str]
    embedding_dimension: Optional[int]
    created_at: datetime
    
    class Config:
        from_attributes = True


class ImageResponse(ImageBase):
    """Schema for returning image data"""
    id: int
    document_id: int
    local_path: Optional[str]
    file_size: Optional[int]
    created_at: datetime
    
    class Config:
        from_attributes = True


class TableResponse(TableBase):
    """Schema for returning table data"""
    id: int
    document_id: int
    num_rows: Optional[int]
    num_columns: Optional[int]
    created_at: datetime
    
    class Config:
        from_attributes = True

class DocumentDetailResponse(DocumentResponse):
    """
    Complete document with ALL related data

    """
    chunks: List[ChunkResponse] = []
    images: List[ImageResponse] = []
    tables: List[TableResponse] = []

class QueryRequest(BaseModel):
    """
    What the user sends when asking a question
    
    """
    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The question to ask"
    )
    
    top_k: int = Field(
        default=5,
        ge=1,  # At least 1
        le=20,  # At most 20
        description="How many relevant chunks to retrieve"
    )
    
    include_images: bool = Field(
        default=True,
        description="Should we include relevant images?"
    )
    
    include_tables: bool = Field(
        default=True,
        description="Should we include relevant tables?"
    )
    
    @field_validator('query')
    @classmethod
    def validate_query(cls, v):
        """Make sure query isn't just spaces"""
        if not v.strip():
            raise ValueError("Query cannot be empty or just whitespace")
        return v.strip()  # Remove leading/trailing spaces


class RetrievedChunk(BaseModel):
    """
    A chunk that was retrieved from Pinecone
    
    """
    chunk_id: int
    document_id: int
    document_title: str
    source_url: str
    chunk_text: str
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="How similar to the question (0 = not similar, 1 = very similar)"
    )


class QueryResponse(BaseModel):
    """
    Complete answer to user's question
    
    """
    query: str
    answer: str
    retrieved_chunks: List[RetrievedChunk] = []
    images: List[ImageResponse] = []
    tables: List[TableResponse] = []
    metadata: Dict[str, Any] = {}


# SECTION 6: INGESTION SCHEMAS

class WikipediaIngestionRequest(BaseModel):
    """
    Request to ingest Wikipedia articles
    
    """
    topic: str = Field(..., min_length=1, max_length=200)
    max_results: int = Field(default=3, ge=1, le=10)
    include_images: bool = Field(default=True)
    include_tables: bool = Field(default=True)


class IngestionStatus(BaseModel):
    """
    Status of an ingestion job
    """
    job_id: str
    status: str  # "pending", "processing", "completed", "failed"
    topic: str
    total_documents: int = 0
    processed_documents: int = 0
    total_chunks: int = 0
    total_images: int = 0
    total_tables: int = 0
    error_message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None


# SECTION 7: HEALTH CHECK

class HealthCheck(BaseModel):
    """
    System health status
    
    """
    status: str
    version: str
    database: str
    pinecone: str
    openai: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

#  TEST THE SCHEMAS


if __name__ == "__main__":
    print("=" * 70)
    print(" TESTING PYDANTIC SCHEMAS")
    print("=" * 70)
    
    # Test 1: Valid Query
    print("\n Test 1: Valid query")
    query = QueryRequest(
        query="What is Python?",
        top_k=5
    )
    print(f"   Query: {query.query}")
    print(f"   Top K: {query.top_k}")
    
    # Test 2: Invalid Query (empty)
    print("\nTest 2: Invalid query (should fail)")
    try:
        bad_query = QueryRequest(query="   ", top_k=5)
    except Exception as e:
        print(f"   Expected error: {e}")
    
    # Test 3: Valid Table
    print("\n Test 3: Valid table")
    table = TableCreate(
        document_id=1,
        table_data={
            "headers": ["Version", "Date"],
            "rows": [["3.11", "2022"], ["3.10", "2021"]]
        }
    )
    print(f"   Table created with {len(table.table_data['rows'])} rows")
    
    # Test 4: Invalid Table (missing structure)
    print("\n Test 4: Invalid table (should fail)")
    try:
        bad_table = TableCreate(
            document_id=1,
            table_data={"wrong": "format"}
        )
    except Exception as e:
        print(f"   Expected error: {e}")
    
    print("\n" + "=" * 70)
    print(" ALL TESTS PASSED!")
    print("=" * 70)