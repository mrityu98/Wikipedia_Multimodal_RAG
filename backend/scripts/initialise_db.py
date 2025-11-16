"""
Database Initialization Script

This script initializes the SQLite database for the multimodal RAG system.
It creates all necessary tables and optionally seeds initial data.
"""

import sys
import argparse
from pathlib import Path

# Add backend directory to path
backend_path = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_path))

try:
    from app.models.database import DatabaseManager, Document, Chunk, Image, Table
except ImportError as e:
    print(f"   Error: Could not import database module.")
    print(f"   Make sure database.py exists in: {backend_path}/app/models/")
    print(f"   Error details: {e}")
    sys.exit(1)


def initialize_database(database_url: str, reset: bool = False, seed: bool = False):
    """
    Initialize the database with all necessary tables.
    
    """
    print(" Initializing database...")
    
    # Extract clean path from database URL
    if database_url.startswith("sqlite:///"):
        db_path = Path(database_url.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        print(f" Database location: {db_path}")
    
    # Initialize database manager
    db_manager = DatabaseManager(database_url)
    
    # Reset database if requested
    if reset:
        print("\n  RESET MODE: Dropping all existing tables...")
        confirmation = input("Are you sure? This will delete all data! (yes/no): ")
        if confirmation.lower() == "yes":
            db_manager.drop_tables()
        else:
            print(" Reset cancelled")
            return
    
    # Create all tables with individual confirmation messages
    from sqlalchemy import inspect
    db_manager.create_tables()
    
    # Get list of created tables
    inspector = inspect(db_manager.engine)
    table_names = inspector.get_table_names()
    
    for table_name in table_names:
        print(f" Created table: {table_name}")
    
    # Seed database if requested
    if seed:
        print("\n Seeding database with sample data...")
        seed_database(db_manager)
    else:
        print(" Database initialized successfully!")


def seed_database(db_manager: DatabaseManager):
    """
    Add sample data for testing purposes.
    
    """
    session = db_manager.get_session()
    
    try:
        # Sample Document 1: Python
        doc1 = Document(
            title="Python (programming language)",
            source_url="https://en.wikipedia.org/wiki/Python_(programming_language)",
            content_type="article",
            extra_metadata={
                "language": "en",
                "word_count": 5000,
                "categories": ["Programming languages", "Python"]
            }
        )
        session.add(doc1)
        session.flush()  # Get the ID without committing
        
        # Sample chunks for Python article
        chunks_data = [
            "Python is a high-level, interpreted programming language with dynamic semantics. Its high-level built-in data structures, combined with dynamic typing and dynamic binding, make it very attractive for Rapid Application Development.",
            "Python's simple, easy to learn syntax emphasizes readability and therefore reduces the cost of program maintenance. Python supports modules and packages, which encourages program modularity and code reuse.",
            "The Python interpreter and the extensive standard library are available in source or binary form without charge for all major platforms, and can be freely distributed."
        ]
        
        for idx, chunk_text in enumerate(chunks_data):
            chunk = Chunk(
                document_id=doc1.id,
                chunk_text=chunk_text,
                chunk_index=idx,
                vector_id=f"doc_{doc1.id}_chunk_{idx}",
                token_count=len(chunk_text.split())
            )
            session.add(chunk)
        
        # Sample image for Python article
        img1 = Image(
            document_id=doc1.id,
            image_url="https://upload.wikimedia.org/wikipedia/commons/python_logo.png",
            local_path="data/images/python_logo_1.png",
            caption="Python programming language logo",
            alt_text="Python logo",
            width=800,
            height=600
        )
        session.add(img1)
        
        # Sample table for Python article
        table1 = Table(
            document_id=doc1.id,
            table_data={
                "headers": ["Version", "Release Date", "End of Support"],
                "rows": [
                    ["3.11", "2022-10-24", "2027-10"],
                    ["3.10", "2021-10-04", "2026-10"],
                    ["3.9", "2020-10-05", "2025-10"]
                ]
            },
            caption="Python version release history",
            table_index=0,
            num_rows=3,
            num_columns=3
        )
        session.add(table1)
        
        # Sample Document 2: Machine Learning
        doc2 = Document(
            title="Machine Learning",
            source_url="https://en.wikipedia.org/wiki/Machine_learning",
            content_type="article",
            extra_metadata={
                "language": "en",
                "word_count": 7500,
                "categories": ["Machine learning", "Artificial intelligence"]
            }
        )
        session.add(doc2)
        session.flush()
        
        # Sample chunk for ML article
        chunk_ml = Chunk(
            document_id=doc2.id,
            chunk_text="Machine learning is a branch of artificial intelligence and computer science which focuses on the use of data and algorithms to imitate the way that humans learn, gradually improving its accuracy.",
            chunk_index=0,
            vector_id=f"doc_{doc2.id}_chunk_0",
            token_count=35
        )
        session.add(chunk_ml)
        
        # Commit all changes
        session.commit()
        
        print(" Sample data added:")
        print(f"   • {doc1.title} (with {len(chunks_data)} chunks, 1 image, 1 table)")
        print(f"   • {doc2.title} (with 1 chunk)")
        
    except Exception as e:
        session.rollback()
        print(f" Error seeding database: {e}")
        raise
    finally:
        session.close()


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Initialize the multimodal RAG database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic initialization
  python backend/scripts/initialize_db.py
  
  # Reset and recreate tables (CAUTION: destroys data)
  python backend/scripts/initialize_db.py --reset
  
  # Initialize with sample data for testing
  python backend/scripts/initialize_db.py --seed
  
  # Reset and seed
  python backend/scripts/initialize_db.py --reset --seed
        """
    )
    
    parser.add_argument(
        "--database-url",
        type=str,
        default="sqlite:///../../data/database/metadata.db",
        help="Database URL (default: sqlite:///../../data/database/metadata.db)"
    )
    
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop all existing tables before creating new ones (CAUTION!)"
    )
    
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Add sample data for testing"
    )
    
    args = parser.parse_args()
    
    try:
        initialize_database(
            database_url=args.database_url,
            reset=args.reset,
            seed=args.seed
        )
    except Exception as e:
        print(f"\n Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()