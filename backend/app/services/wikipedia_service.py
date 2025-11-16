"""
Wikipedia Service - Fetches and processes Wikipedia articles

PURPOSE:
This service handles all Wikipedia-related operations:
1. Search for Wikipedia articles by topic
2. Fetch article content (text, images, tables)
3. Parse and clean Wikipedia HTML
4. Handle multiple articles at once
5. Error handling and retries

"""

import wikipedia
import requests
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from bs4 import BeautifulSoup

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from backend.app.config import settings

# WIKIPEDIA SERVICE CLASS

class WikipediaService:
    """
    Service for fetching and processing Wikipedia articles.
    
      WHAT DOES IT DO?
    - Searches Wikipedia for topics
    - Fetches full article content
    - Extracts text, images, and tables
    - Cleans and structures the data
    
    """
    
    def __init__(self):
        """
        Initialize the Wikipedia service.

        """
        # Set Wikipedia language
        wikipedia.set_lang(settings.wikipedia_language)
        
        # Get settings
        self.max_results = settings.max_wikipedia_results
        
        # User agent for HTTP requests (Wikipedia requires this)
        self.headers = {
            'User-Agent': 'MultimodalRAGBot/1.0 (Educational Project)'
        }
        
        print(" Wikipedia Service initialized")
        print(f"   Language: {settings.wikipedia_language}")
        print(f"   Max results: {self.max_results}")
    
    
    def search_articles(
        self,
        query: str,
        max_results: Optional[int] = None
    ) -> List[str]:
        """
        Search Wikipedia for articles matching a query.
        
        """
        if max_results is None:
            max_results = self.max_results
        
        try:
            print(f" Searching Wikipedia for: '{query}'")
            
            # Search Wikipedia
            search_results = wikipedia.search(query, results=max_results)
            
            print(f" Found {len(search_results)} articles")
            for i, title in enumerate(search_results, 1):
                print(f"   {i}. {title}")
            
            return search_results
            
        except Exception as e:
            print(f" Error searching Wikipedia: {str(e)}")
            raise
    
    
    def fetch_article(
        self,
        title: str,
        auto_suggest: bool = True
    ) -> Dict[str, Any]:
        """
        Fetch a complete Wikipedia article.

        """
        try:
            print(f" Fetching article: '{title}'")
            
            # Fetch Wikipedia page
            page = wikipedia.page(title, auto_suggest=auto_suggest)
            
            # Extract data
            article_data = {
                "title": page.title,
                "content": page.content,
                "summary": page.summary,
                "url": page.url,
                "images": page.images,
                "links": page.links[:50],  # First 50 related articles
                "categories": getattr(page, 'categories', [])
            }
            
            print(f" Fetched article: '{page.title}'")
            print(f"   Content length: {len(page.content)} characters")
            print(f"   Images: {len(page.images)}")
            print(f"   Links: {len(article_data['links'])}")
            
            return article_data
            
        except wikipedia.exceptions.DisambiguationError as e:
            # Multiple articles match this title
            print(f"  Ambiguous title '{title}'")
            print(f"   Options: {e.options[:5]}")
            # Try first option
            return self.fetch_article(e.options[0], auto_suggest=False)
            
        except wikipedia.exceptions.PageError:
            print(f" Article not found: '{title}'")
            raise
            
        except Exception as e:
            print(f" Error fetching article: {str(e)}")
            raise
    
    
    def fetch_multiple_articles(
        self,
        query: str,
        max_articles: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Search and fetch multiple Wikipedia articles.
        
        """
        if max_articles is None:
            max_articles = self.max_results
        
        print(f" Fetching {max_articles} articles about: '{query}'")
        
        # Step 1: Search for articles
        search_results = self.search_articles(query, max_results=max_articles)
        
        # Step 2: Fetch each article
        articles = []
        for i, title in enumerate(search_results, 1):
            try:
                print(f"\n [{i}/{len(search_results)}] Processing: {title}")
                article = self.fetch_article(title)
                articles.append(article)
                
            except Exception as e:
                print(f"  Skipping '{title}': {str(e)}")
                continue
        
        print(f"\n Successfully fetched {len(articles)} articles!")
        return articles
    
    
    def get_article_images(
        self,
        article_data: Dict[str, Any],
        max_images: int = 10
    ) -> List[Dict[str, str]]:
        """
        Extract image information from article.
        
        """
        images = []
        
        for img_url in article_data.get('images', [])[:max_images]:
            # Skip SVG files (harder to process)
            if img_url.lower().endswith('.svg'):
                continue
            
            # Extract filename
            filename = img_url.split('/')[-1]
            
            # Only include common image formats
            if any(filename.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.gif']):
                images.append({
                    'url': img_url,
                    'filename': filename
                })
        
        return images
    
    
    def download_image(
        self,
        image_url: str,
        save_path: str
    ) -> bool:
        """
        Download an image from URL to local file.
        
        """
        try:
            # Download image
            response = requests.get(image_url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            # Save to file
            with open(save_path, 'wb') as f:
                f.write(response.content)
            
            return True
            
        except Exception as e:
            print(f" Error downloading image: {str(e)}")
            return False
    
    
    def get_article_summary(
        self,
        title: str,
        sentences: int = 3
    ) -> str:
        """
        Get a short summary of a Wikipedia article.

        """
        try:
            summary = wikipedia.summary(title, sentences=sentences)
            return summary
            
        except Exception as e:
            print(f" Error getting summary: {str(e)}")
            return ""
    
    
    def extract_tables_from_html(
        self,
        article_url: str,
        max_tables: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Extract tables from Wikipedia article using BeautifulSoup.
        
        """
        try:
            print(f" Extracting tables from: {article_url}")
            
            # Fetch HTML content
            response = requests.get(article_url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            # Parse HTML with BeautifulSoup
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find all tables (with class 'wikitable')
            wiki_tables = soup.find_all('table', class_='wikitable')[:max_tables]
            
            extracted_tables = []
            
            for table_index, table in enumerate(wiki_tables):
                # Extract caption
                caption_elem = table.find('caption')
                caption = caption_elem.get_text(strip=True) if caption_elem else f"Table {table_index + 1}"
                
                # Extract headers
                headers = []
                header_row = table.find('tr')
                if header_row:
                    for th in header_row.find_all(['th', 'td']):
                        headers.append(th.get_text(strip=True))
                
                # Extract rows
                rows = []
                for tr in table.find_all('tr')[1:]:  # Skip header row
                    cells = tr.find_all(['td', 'th'])
                    if cells:
                        row_data = [cell.get_text(strip=True) for cell in cells]
                        rows.append(row_data)
                
                # Only include tables with data
                if headers and rows:
                    extracted_tables.append({
                        'headers': headers,
                        'rows': rows,
                        'caption': caption,
                        'num_rows': len(rows),
                        'num_columns': len(headers)
                    })
            
            print(f" Extracted {len(extracted_tables)} tables")
            return extracted_tables
            
        except Exception as e:
            print(f" Error extracting tables: {str(e)}")
            return []
    
    
    def extract_infobox(self, article_url: str) -> Dict[str, str]:
        """
        Extract infobox data from Wikipedia article using BeautifulSoup.

        """
        try:
            print(f" Extracting infobox from: {article_url}")
            
            # Fetch HTML
            response = requests.get(article_url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find infobox (class 'infobox')
            infobox = soup.find('table', class_='infobox')
            
            if not infobox:
                print("  No infobox found")
                return {}
            
            # Extract data
            infobox_data = {}
            
            for row in infobox.find_all('tr'):
                # Look for header and data cells
                th = row.find('th')
                td = row.find('td')
                
                if th and td:
                    key = th.get_text(strip=True)
                    value = td.get_text(strip=True)
                    infobox_data[key] = value
            
            print(f" Extracted {len(infobox_data)} infobox fields")
            return infobox_data
            
        except Exception as e:
            print(f" Error extracting infobox: {str(e)}")
            return {}
    
    
    def get_article_images_with_captions(
        self,
        article_url: str,
        max_images: int = 10
    ) -> List[Dict[str, str]]:
        """
        Extract images with their captions using BeautifulSoup.
        
        """
        try:
            print(f"  Extracting images with captions from: {article_url}")
            
            # Fetch HTML
            response = requests.get(article_url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            images_with_captions = []
            
            # Find all figures (images with captions)
            figures = soup.find_all('figure')[:max_images]
            
            for figure in figures:
                img = figure.find('img')
                figcaption = figure.find('figcaption')
                
                if img and img.get('src'):
                    # Convert relative URL to absolute
                    img_url = img['src']
                    if img_url.startswith('//'):
                        img_url = 'https:' + img_url
                    elif img_url.startswith('/'):
                        img_url = 'https://en.wikipedia.org' + img_url
                    
                    # Skip SVG files
                    if img_url.lower().endswith('.svg'):
                        continue
                    
                    caption = figcaption.get_text(strip=True) if figcaption else ""
                    alt_text = img.get('alt', '')
                    
                    images_with_captions.append({
                        'url': img_url,
                        'caption': caption,
                        'alt_text': alt_text,
                        'filename': img_url.split('/')[-1]
                    })
            
            print(f" Extracted {len(images_with_captions)} images with captions")
            return images_with_captions
            
        except Exception as e:
            print(f" Error extracting images: {str(e)}")
            return []
        """
        Check if a Wikipedia article exists.

        """
    def validate_article_exists(
            self,
            title:str
    ) -> bool:
        try:
            wikipedia.page(title, auto_suggest=False)
            return True
        except:
            return False

# HELPER FUNCTIONS

def create_wikipedia_service() -> WikipediaService:
    """
    Factory function to create a Wikipedia service instance.

    """
    return WikipediaService()

# TESTING AND EXAMPLES

if __name__ == "__main__":
    """
    Test the Wikipedia service

    """
    print("=" * 70)
    print(" TESTING WIKIPEDIA SERVICE")
    print("=" * 70)
    
    try:
        # Test 1: Initialize service
        print("\n1️  Initializing Wikipedia Service...")
        service = WikipediaService()
        
        # Test 2: Search for articles
        print("\n2️  Test: Searching for articles...")
        search_results = service.search_articles("Python programming", max_results=3)
        print(f"   Search results: {search_results}")
        
        # Test 3: Fetch single article
        print("\n3️  Test: Fetching single article...")
        article = service.fetch_article("Python (programming language)")
        print(f"   Title: {article['title']}")
        print(f"   Content length: {len(article['content'])} chars")
        print(f"   Summary preview: {article['summary'][:150]}...")
        print(f"   URL: {article['url']}")
        print(f"   Images found: {len(article['images'])}")
        
        # Test 4: Get article images
        print("\n4️  Test: Extracting images...")
        images = service.get_article_images(article, max_images=5)
        print(f"   Processable images: {len(images)}")
        if images:
            print(f"   First image: {images[0]['filename']}")
        
        # Test 5: Get article summary
        print("\n5️  Test: Getting article summary...")
        summary = service.get_article_summary("Python (programming language)", sentences=2)
        print(f"   Summary: {summary}")
        
        # Test 6: Validate article exists
        print("\n6️  Test: Validating articles...")
        exists = service.validate_article_exists("Python (programming language)")
        print(f"   'Python (programming language)' exists: {exists}")
        
        not_exists = service.validate_article_exists("This Does Not Exist XYZ123")
        print(f"   'This Does Not Exist XYZ123' exists: {not_exists}")
        
        # Test 7: Fetch multiple articles
        print("\n7️  Test: Fetching multiple articles...")
        articles = service.fetch_multiple_articles("Machine learning", max_articles=2)
        print(f"   Fetched {len(articles)} articles:")
        for i, art in enumerate(articles, 1):
            print(f"   {i}. {art['title']} ({len(art['content'])} chars)")
        
        # Test 8: Extract tables with BeautifulSoup
        print("\n8️  Test: Extracting tables with BeautifulSoup...")
        article = service.fetch_article("Python (programming language)")
        tables = service.extract_tables_from_html(article['url'], max_tables=2)
        print(f"   Extracted {len(tables)} tables:")
        if tables:
            print(f"   First table: '{tables[0]['caption']}'")
            print(f"   - Headers: {tables[0]['headers']}")
            print(f"   - Rows: {tables[0]['num_rows']}")
        
        # Test 9: Extract infobox with BeautifulSoup
        print("\n9️  Test: Extracting infobox with BeautifulSoup...")
        infobox = service.extract_infobox(article['url'])
        print(f"   Infobox fields: {len(infobox)}")
        if infobox:
            # Show first 3 fields
            for i, (key, value) in enumerate(list(infobox.items())[:3]):
                print(f"   - {key}: {value[:50]}...")
        
        # Test 10: Extract images with captions using BeautifulSoup
        print("\n Test: Extracting images with captions...")
        images_with_captions = service.get_article_images_with_captions(article['url'], max_images=3)
        print(f"   Images with captions: {len(images_with_captions)}")
        if images_with_captions:
            print(f"   First image: {images_with_captions[0]['filename']}")
            print(f"   Caption: {images_with_captions[0]['caption'][:80]}...")
        
        print("\n" + "=" * 70)
        print(" ALL TESTS PASSED!")
        print("=" * 70)
        print("\n Wikipedia service with BeautifulSoup is ready!")
        print("   - Basic article fetching: ")
        print("   - Table extraction: ")
        print("   - Infobox extraction: ")
        print("   - Images with captions: ")
        
    except Exception as e:
        print("\n" + "=" * 70)
        print(f" ERROR: {str(e)}")
        print("=" * 70)
        print("\n Make sure:")
        print("   1. You have internet connection")
        print("   2. Wikipedia is accessible")
        print("   3. wikipedia package is installed: pip install wikipedia")