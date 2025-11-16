from datetime import datetime
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
    JSON,
)

from sqlalchemy.orm import relationship, Session, sessionmaker, declarative_base

# Base class for all our models
# Think of this as the parent class that gives all tables common functionality
Base = declarative_base()


class Document(Base):
    """
    Stores metadata about Wikipedia articles we've ingested.
    
    """
    __tablename__ = "documents"  # Table name in SQLite
    
    # Primary Key - unique identifier for each document
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # Article title from Wikipedia
    title = Column(String(500), nullable=False, index=True)
    # index=True makes searching by title faster
    
    # Wikipedia URL
    source_url = Column(String(1000), nullable=False, unique=True)
    # unique=True ensures we don't ingest the same article twice
    
    # Type of content: "article", "disambiguation", etc.
    content_type = Column(String(50), default="article")
    
    # When we added this document
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Last time we updated this document
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Extra metadata stored as JSON
    # Example: {"author": "Wikipedia", "language": "en", "word_count": 5000}
    extra_metadata = Column(JSON, nullable=True)
    
    # Relationships - connects this document to its chunks, images, and tables
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")
    images = relationship("Image", back_populates="document", cascade="all, delete-orphan")
    tables = relationship("Table", back_populates="document", cascade="all, delete-orphan")
    # cascade="all, delete-orphan" means: if we delete a document, delete all its chunks/images/tables too
    
    def __repr__(self):
        """String representation for debugging"""
        return f"<Document(id={self.id}, title='{self.title}')>"


class Chunk(Base):
    """
    Stores text chunks from documents.
    """
    __tablename__ = "chunks"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # Which document does this chunk belong to?
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    # ForeignKey creates a relationship to the documents table
    
    # The actual text content
    chunk_text = Column(Text, nullable=False)
    # Text type allows unlimited length (unlike String which has limits)
    
    # Position in the document (0, 1, 2, 3...)
    chunk_index = Column(Integer, nullable=False)
    
    # Reference to the vector stored in Pinecone
    # Format: "doc_123_chunk_0"
    vector_id = Column(String(200), unique=True, index=True)
    
    # Token count for this chunk (for cost tracking)
    token_count = Column(Integer, nullable=True)
    
    # Embedding dimension (usually 1536 for OpenAI text-embedding-3-small)
    embedding_dimension = Column(Integer, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship back to the document
    document = relationship("Document", back_populates="chunks")
    
    def __repr__(self):
        return f"<Chunk(id={self.id}, doc_id={self.document_id}, index={self.chunk_index})>"


class Image(Base):
    """
    Stores metadata about images extracted from Wikipedia articles.
    """
    __tablename__ = "images"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # Which document does this image belong to?
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    
    # Original Wikipedia image URL
    image_url = Column(String(1000), nullable=False)
    
    # Where we saved it locally (relative path)
    local_path = Column(String(500), nullable=True)
    
    # Image caption/description from Wikipedia
    caption = Column(Text, nullable=True)
    
    # Alternative text (for accessibility)
    alt_text = Column(String(500), nullable=True)
    
    # Image dimensions (width x height)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    
    # File size in bytes
    file_size = Column(Integer, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship back to the document
    document = relationship("Document", back_populates="images")
    
    def __repr__(self):
        return f"<Image(id={self.id}, doc_id={self.document_id}, caption='{self.caption}')>"


class Table(Base):
    """
    Stores tabular data extracted from Wikipedia articles.
    
    """
    __tablename__ = "tables"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # Which document does this table belong to?
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    
    # Table data stored as JSON
    # Format: {"headers": [...], "rows": [[...], [...]]}
    table_data = Column(JSON, nullable=False)
    
    # Table caption/title
    caption = Column(Text, nullable=True)
    
    # Position in the document (if multiple tables)
    table_index = Column(Integer, nullable=True)
    
    # Number of rows and columns
    num_rows = Column(Integer, nullable=True)
    num_columns = Column(Integer, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship back to the document
    document = relationship("Document", back_populates="tables")
    
    def __repr__(self):
        return f"<Table(id={self.id}, doc_id={self.document_id}, rows={self.num_rows})>"


# Database Session Management
class DatabaseManager:
    """
    Manages database connections and sessions.
    """
    
    def __init__(self, database_url: str):
        """
        Initialize database connection.
        
        """
        # Create engine - this is the connection to the database
        self.engine = create_engine(
            database_url,
            echo=False,  # Set to True to see SQL queries in console (useful for debugging)
            connect_args={"check_same_thread": False}  # Needed for SQLite with FastAPI
        )
        
        # Create session factory
        self.SessionLocal = sessionmaker(
            autocommit=False,  # Don't auto-commit changes (we control when to save)
            autoflush=False,   # Don't auto-flush changes
            bind=self.engine   # Bind to our engine
        )
    
    def create_tables(self):
        """
        Create all tables in the database.
        """
        Base.metadata.create_all(bind=self.engine)
        print(" Database tables created successfully!")
    
    def drop_tables(self):
        """
        Drop all tables.
        """
        Base.metadata.drop_all(bind=self.engine)
        print("  All database tables dropped!")
    
    def get_session(self) -> Session:
        """
        Get a new database session.
        
        """
        return self.SessionLocal()
    
    def __repr__(self):
        return f"<DatabaseManager(engine={self.engine})>"


# Example usage and testing
if __name__ == "__main__":
    # Test the database models
    from pathlib import Path
    
    # Create a test database
    test_db_path = Path("./test_metadata.db")
    database_url = f"sqlite:///{test_db_path}"
    
    # Initialize database manager
    db_manager = DatabaseManager(database_url)
    
    # Create tables
    db_manager.create_tables()
    
    # Create a test session
    session = db_manager.get_session()
    
    try:
        # Create a test document
        doc = Document(
            title="Python (programming language)",
            source_url="https://en.wikipedia.org/wiki/Python_(programming_language)",
            content_type="article",
            extra_metadata={"language": "en", "word_count": 5000}
        )
        session.add(doc)
        session.commit()
        
        # Create a test chunk
        chunk = Chunk(
            document_id=doc.id,
            chunk_text="Python is a high-level, interpreted programming language...",
            chunk_index=0,
            vector_id="doc_1_chunk_0",
            token_count=50
        )
        session.add(chunk)
        session.commit()
        
        print(f" Created document: {doc}")
        print(f" Created chunk: {chunk}")
        
        # Query the database
        all_docs = session.query(Document).all()
        print(f"\n Total documents: {len(all_docs)}")
        for d in all_docs:
            print(f"  - {d.title}")
        
    finally:
        session.close()
    
    print("\n Database test completed!")
    print(f" Test database created at: {test_db_path}")