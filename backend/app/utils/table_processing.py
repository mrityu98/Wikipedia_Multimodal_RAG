"""
Table extraction and processing utilities for Wikipedia articles.
"""

import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Any
from sqlalchemy.orm import Session


def extract_tables_from_html(
    html_content: str,
    table_class: str = 'wikitable',
    max_tables: int = 10
) -> List[Dict[str, Any]]:
    """
    Extract tables from HTML content.
    
    Args:
        html_content: HTML content to parse
        table_class: CSS class name for tables (default: 'wikitable' for Wikipedia)
        max_tables: Maximum number of tables to extract
    
    Returns:
        List of dictionaries containing table data:
        [
            {
                'headers': ['Column 1', 'Column 2', ...],
                'rows': [
                    ['cell1', 'cell2', ...],
                    ['cell1', 'cell2', ...],
                    ...
                ],
                'caption': 'Table caption'
            },
            ...
        ]
    """
    tables_data = []
    
    try:
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Find all tables with the specified class
        tables = soup.find_all('table', class_=table_class, limit=max_tables)
        
        for table in tables:
            try:
                # Extract caption
                caption_tag = table.find('caption')
                caption = caption_tag.get_text(strip=True) if caption_tag else ''
                
                # Extract headers
                headers = []
                header_row = table.find('tr')
                if header_row:
                    header_cells = header_row.find_all(['th', 'td'])
                    headers = [cell.get_text(strip=True) for cell in header_cells]
                
                # Extract rows
                rows = []
                data_rows = table.find_all('tr')[1:] if header_row else table.find_all('tr')
                
                for row in data_rows:
                    cells = row.find_all(['td', 'th'])
                    if cells:  # Only add non-empty rows
                        row_data = [cell.get_text(strip=True) for cell in cells]
                        rows.append(row_data)
                
                # Only add table if it has both headers and rows
                if headers and rows:
                    tables_data.append({
                        'headers': headers,
                        'rows': rows,
                        'caption': caption
                    })
            
            except Exception as e:
                # Skip malformed tables
                continue
        
    except Exception as e:
        print(f"Error parsing HTML for tables: {str(e)}")
    
    return tables_data


def extract_and_save_tables(
    session: Session,
    document,
    article_url: str,
    table_extractor=None,
    verbose: bool = True
) -> int:
    """
    Extract tables from a Wikipedia page and save them to the database.
    
    1. Fetches the Wikipedia page HTML
    2. Extracts tables using extract_tables_from_html function
    3. Validates table data (headers and rows)
    4. Saves valid tables to the database with proper metadata
    
    Args:
        session: SQLAlchemy database session
        document: Document object to associate tables with
        article_url: URL of the Wikipedia article
        table_extractor: Function to extract tables (optional, uses extract_tables_from_html by default)
        verbose: Whether to print progress messages (default: True)
    
    Returns:
        Number of tables successfully saved
    """
    # Import here to avoid circular imports
    from backend.app.models.database import Table
    from backend.app.config import settings
    
    # Use default extractor if none provided
    if table_extractor is None:
        table_extractor = extract_tables_from_html
    
    tables_saved = 0
    
    if verbose:
        print("\n" + "="*80)
        print("STEP 9: EXTRACTING TABLES")
        print("="*80)
    
    try:
        # Fetch Wikipedia page HTML
        headers = {
            'User-Agent': 'MultimodalRAGBot/1.0 (Educational Project; Python/Requests)'
        }
        
        if verbose:
            print(f"   Fetching page HTML for tables...")
        
        response = requests.get(article_url, headers=headers, timeout=10)
        response.raise_for_status()
        html_content = response.text
        
        if verbose:
            print(f" HTML fetched")
            print(f" Extracting tables with class='wikitable'...")
        
        # Extract tables using our utility (looks for 'wikitable' class)
        tables_data = table_extractor(
            html_content,
            table_class='wikitable',  # Wikipedia uses 'wikitable' class
            max_tables=settings.max_tables  # Limit from settings
        )
        
        if verbose:
            print(f" Found {len(tables_data)} tables")
        
        for idx, tbl_data in enumerate(tables_data):
            try:
                # Validate table has data
                headers_list = tbl_data.get('headers', [])
                rows_list = tbl_data.get('rows', [])
                
                if not headers_list or not rows_list:
                    if verbose:
                        print(f"  Skipping table {idx + 1} (no data)")
                    continue
                
                # Prepare table data in correct JSON format
                table_json = {
                    'headers': headers_list,
                    'rows': rows_list
                }
                
                caption = tbl_data.get('caption', f'Table {idx + 1}')
                
                if verbose:
                    print(f"  Table {idx + 1}: {caption[:50]}")
                    print(f"  • {len(rows_list)} rows × {len(headers_list)} columns")
                
                table = Table(
                    document_id=document.id,
                    table_data=table_json,
                    caption=caption[:settings.caption_limit] if caption else '',
                    table_index=idx,
                    num_rows=len(rows_list),
                    num_columns=len(headers_list)
                )
                session.add(table)
                tables_saved += 1
                
                # Limit to reasonable number
                if tables_saved >= settings.max_tables:
                    if verbose:
                        print(f" Reached limit of {settings.max_tables} tables")
                    break
            
            except Exception as e:
                if verbose:
                    print(f"  Failed to save table {idx + 1}: {str(e)}")
                continue
        
        session.commit()
        
        if verbose:
            print(f" Successfully saved {tables_saved} tables")
        
    except Exception as e:
        if verbose:
            print(f" Table extraction failed: {str(e)}")
            import traceback
            traceback.print_exc()
            print(f"   Continuing without tables...")
    
    return tables_saved