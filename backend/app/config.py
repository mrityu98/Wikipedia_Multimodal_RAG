"""
Configuration management for the Multimodal RAG system.
Loads environment variables and provides application settings.
"""

import os
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Load environment variables from .env file
# This looks for a .env file in the project root and loads all variables
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    
     HOW IT WORKS:
    1. Reads variables from .env file
    2. Converts strings to appropriate types (int, bool, etc.)
    3. Provides default values if not set
    4. Validates that required fields are present
    """

    # APPLICATION INFO

    app_name: str = os.getenv("APP_NAME", "Multimodal RAG System")
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    debug: bool = os.getenv("DEBUG", "False").lower() == "true"
    
    # API KEYS

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    langchain_api_key: Optional[str] = os.getenv("LANGCHAIN_API_KEY")
    
    # LANGCHAIN TRACING (OPTIONAL DEBUGGING)

    langchain_tracing_v2: bool = os.getenv("LANGCHAIN_TRACING_V2", "False").lower() == "true"
    langchain_project: str = os.getenv("LANGCHAIN_PROJECT", "multimodal-rag-system")
    
    # PINECONE CONFIGURATION
    pinecone_environment: str = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "wikipedia-multimodal-rag")
    pinecone_metadata_limit:int =int(os.getenv("PINECONE_METADATA_LIMIT","500"))
    pinecone_doc_title_metadata_limit:int =int(os.getenv("PINECONE_DOC_TITLE_METADATA_LIMIT","200"))
    pinecone_upsert_batch_size:int=int(os.getenv("PINECONE_UPSERT_BATCH_SIZE","100"))

    # DATABASE CONFIGURATION
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./data/database/metadata.db")
    
    # SERVER CONFIGURATION
    backend_host: str = os.getenv("BACKEND_HOST", "0.0.0.0")
    backend_port: int = int(os.getenv("BACKEND_PORT", "8000"))
    streamlit_port: int = int(os.getenv("STREAMLIT_PORT", "8501"))
    request_timeout: int = int(os.getenv("REQUEST_TIMEOUT","10"))

    # EMBEDDING MODEL CONFIGURATION
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    embedding_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "1536"))
    
    # LLM (GPT) CONFIGURATION
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "2000"))
   
    # RETRIEVAL CONFIGURATION

    top_k_results: int = int(os.getenv("TOP_K_RESULTS", "5"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    min_chunk_size: int = int(os.getenv("MIN_CHUNK_SIZE","50"))

    # WIKIPEDIA CONFIGURATION

    max_wikipedia_results: int = int(os.getenv("MAX_WIKIPEDIA_RESULTS", "3"))
    wikipedia_language: str = os.getenv("WIKIPEDIA_LANGUAGE", "en")
    max_chars_content:int = int(os.getenv("MAX_CHARS","100000"))
    max_docs:int = int(os.getenv("MAX_DOCS","1"))

    #IMAGE CONFIGURATION

    image_download_timeout:int = int(os.getenv("IMAGE_DOWNLOAD_TIMEOUT","15"))
    width_attribute :int = int (os.getenv("WIDTH_ATTRIBUTE","50"))
    image_url_limit: int =int (os.getenv("IMAGE_URL_LIMIT","1000"))
    caption_limit: int = int (os.getenv("CAPTION_LIMIT","500"))
    alt_text_limit: int = int (os.getenv("ALT_TEXT_LIMIT","500"))
    max_images: int = int(os.getenv("MAX_IMAGES","10"))
    max_tables: int = int(os.getenv("MAX_TABLES","10"))

    # DIRECTORY PATHS (COMPUTED AUTOMATICALLY)
    
    @property
    def data_dir(self) -> Path:
        """Main data directory: data/"""
        return Path(__file__).parent.parent.parent / "data"
    
    @property
    def raw_data_dir(self) -> Path:
        """Raw Wikipedia HTML/text: data/raw/"""
        return self.data_dir / "raw"
    
    @property
    def processed_data_dir(self) -> Path:
        """Processed chunks: data/processed/"""
        return self.data_dir / "processed"
    
    @property
    def images_dir(self) -> Path:
        """Downloaded images: data/images/"""
        return self.data_dir / "images"
    
    @property
    def database_dir(self) -> Path:
        """SQLite database: data/database/"""
        return self.data_dir / "database"
    
    # VALIDATION METHODS
    
    def validate_api_keys(self) -> None:
        """
        Check that required API keys are set
        
        Raises ValueError if any required key is missing
        """
        if not self.openai_api_key:
            raise ValueError("❌ OPENAI_API_KEY is not set in .env file!")
        if not self.pinecone_api_key:
            raise ValueError("❌ PINECONE_API_KEY is not set in .env file!")
        
        print("✅ All required API keys are set!")
    
    def create_directories(self) -> None:
        """
        Create all necessary directories if they don't exist
        """
        directories = [
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.images_dir,
            self.database_dir,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        print("✅ All directories created/verified!")
    
    # PYDANTIC CONFIGURATION
    class Config:
        """Pydantic configuration"""
        case_sensitive = False
        env_file = ".env"
        env_file_encoding = "utf-8"

# CREATE GLOBAL SETTINGS INSTANCE
settings = Settings()

# Validate on import
try:
    settings.validate_api_keys()
except ValueError as e:
    print(f"⚠️  Warning: {e}")
    print("💡 Please set your API keys in the .env file")

# Create directories
settings.create_directories()

# HELPER FUNCTION

def get_settings() -> Settings:
    """
    Get the settings instance
    
    This is useful for dependency injection in FastAPI
    """
    return settings

# TEST CONFIGURATION

if __name__ == "__main__":
    """
    Run this file directly to test your configuration:
    python backend/app/config.py
    """
    print("=" * 70)
    print("🔧 CONFIGURATION TEST")
    print("=" * 70)
    
    print(f"\n Application Info:")
    print(f"   Name: {settings.app_name}")
    print(f"   Version: {settings.app_version}")
    print(f"   Debug Mode: {settings.debug}")
    
    print(f"\n API Keys:")
    print(f"   OpenAI: {'✅ Set' if settings.openai_api_key else '❌ Not Set'}")
    print(f"   Pinecone: {'✅ Set' if settings.pinecone_api_key else '❌ Not Set'}")
    print(f"   LangChain: {'✅ Set' if settings.langchain_api_key else '❌ Not Set (Optional)'}")
    
    print(f"\n AI Models:")
    print(f"   Embedding Model: {settings.embedding_model}")
    print(f"   Embedding Dimension: {settings.embedding_dimension}")
    print(f"   LLM Model: {settings.llm_model}")
    print(f"   Temperature: {settings.llm_temperature}")
    print(f"   Max Tokens: {settings.max_tokens}")
    
    print(f"\n Retrieval Settings:")
    print(f"   Top K Results: {settings.top_k_results}")
    print(f"   Chunk Size: {settings.chunk_size}")
    print(f"   Chunk Overlap: {settings.chunk_overlap}")
    
    print(f"\n Server Settings:")
    print(f"   Backend: http://{settings.backend_host}:{settings.backend_port}")
    print(f"   Streamlit: http://localhost:{settings.streamlit_port}")
    
    print(f"\n Directory Paths:")
    print(f"   Data: {settings.data_dir}")
    print(f"   Images: {settings.images_dir}")
    print(f"   Database: {settings.database_dir}")
    
    print(f"\n  Database:")
    print(f"   URL: {settings.database_url}")
    
    print(f"\n Pinecone:")
    print(f"   Environment: {settings.pinecone_environment}")
    print(f"   Index Name: {settings.pinecone_index_name}")
    
    print("\n" + "=" * 70)
    print(" Configuration test completed!")
    print("=" * 70)