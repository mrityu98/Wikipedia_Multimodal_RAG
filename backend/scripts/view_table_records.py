"""
View Table Records - Shows raw table metadata

"""

import sys
from pathlib import Path

# Add project root to path
backend_path = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(backend_path))

from backend.app.config import settings
from backend.app.models.database import DatabaseManager, Table, Document
import json


def view_table_records():
    """View all records from the 'tables' table"""
    
    print("=" * 100)
    print(" TABLE RECORDS FROM 'tables' TABLE IN SQLITE")
    print("=" * 100)
    
    db_manager = DatabaseManager(settings.database_url)
    session = db_manager.get_session()
    
    try:
        # Query all table records
        tables = session.query(Table).all()
        
        if not tables:
            print("\n  No tables found in database!")
            return
        
        print(f"\n Found {len(tables)} table record(s)\n")
        
        # Display each record
        for table in tables:
            # Get document info
            doc = session.query(Document).filter(
                Document.id == table.document_id
            ).first()
            
            print("=" * 100)
            print(f"TABLE RECORD #{table.id}")
            print("=" * 100)
            
            print(f"\n METADATA:")
            print(f"   ID:              {table.id}")
            print(f"   Document ID:     {table.document_id}")
            print(f"   Document Title:  {doc.title if doc else 'N/A'}")
            print(f"   Caption:         {table.caption}")
            print(f"   Table Index:     {table.table_index}")
            print(f"   Num Rows:        {table.num_rows}")
            print(f"   Num Columns:     {table.num_columns}")
            print(f"   Created At:      {table.created_at}")
            
            print(f"\n TABLE_DATA (JSON):")
            print("-" * 100)
            
            # Pretty print the JSON
            table_data = table.table_data
            
            # If it's a string, parse it
            if isinstance(table_data, str):
                table_data = json.loads(table_data)
            
            # Pretty print JSON
            print(json.dumps(table_data, indent=2, ensure_ascii=False))
            
            print("-" * 100)
            print()
        
        print("=" * 100)
        print(f" DISPLAYED {len(tables)} TABLE RECORD(S)")
        print("=" * 100)
        
    finally:
        session.close()


def view_table_record_by_id(table_id: int):
    """View a specific table record by ID"""
    
    print("=" * 100)
    print(f" TABLE RECORD #{table_id}")
    print("=" * 100)
    
    db_manager = DatabaseManager(settings.database_url)
    session = db_manager.get_session()
    
    try:
        table = session.query(Table).filter(Table.id == table_id).first()
        
        if not table:
            print(f"\n Table record with ID {table_id} not found!")
            return
        
        # Get document
        doc = session.query(Document).filter(
            Document.id == table.document_id
        ).first()
        
        print(f"\n METADATA:")
        print(f"   ID:              {table.id}")
        print(f"   Document ID:     {table.document_id}")
        print(f"   Document Title:  {doc.title if doc else 'N/A'}")
        print(f"   Caption:         {table.caption}")
        print(f"   Table Index:     {table.table_index}")
        print(f"   Num Rows:        {table.num_rows}")
        print(f"   Num Columns:     {table.num_columns}")
        print(f"   Created At:      {table.created_at}")
        
        print(f"\n RAW TABLE_DATA:")
        print("-" * 100)
        print(f"Type: {type(table.table_data)}")
        print(f"\nContent:")
        
        table_data = table.table_data
        if isinstance(table_data, str):
            table_data = json.loads(table_data)
        
        print(json.dumps(table_data, indent=2, ensure_ascii=False))
        print("-" * 100)
        
        print("\n" + "=" * 100)
        
    finally:
        session.close()


def show_table_schema():
    """Show the schema of the 'tables' table"""
    
    print("=" * 100)
    print(" SCHEMA OF 'tables' TABLE")
    print("=" * 100)
    
    print("""
Table: tables
Columns:
    1. id              - INTEGER (Primary Key, Auto-increment)
    2. document_id     - INTEGER (Foreign Key → documents.id)
    3. table_data      - JSON (Contains headers and rows)
    4. caption         - TEXT (Table title/caption)
    5. table_index     - INTEGER (Position in document)
    6. num_rows        - INTEGER (Number of data rows)
    7. num_columns     - INTEGER (Number of columns)
    8. created_at      - DATETIME (When record was created)

    """)
    
    print("=" * 100)

# COMMAND LINE INTERFACE

if __name__ == "__main__":
    """
    Run this script to view table records

    """
    
    import argparse
    
    parser = argparse.ArgumentParser(description="View table records from database")
    parser.add_argument('--id', type=int, help='View specific table record by ID')
    parser.add_argument('--schema', action='store_true', help='Show table schema')
    
    args = parser.parse_args()
    
    if args.schema:
        show_table_schema()
    elif args.id:
        view_table_record_by_id(args.id)
    else:
        view_table_records()