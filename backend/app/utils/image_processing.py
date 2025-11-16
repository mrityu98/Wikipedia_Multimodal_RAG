"""
Extract and download images from Wikipedia articles during ingestion.
Handles filtering, downloading, metadata extraction, and database storage.
"""

import sys
from pathlib import Path
import os
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Any, Optional

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))

# SIMPLE UTILITY FUNCTIONS (No imports needed)

def download_image(url: str, save_path: str, timeout: int = 15) -> bool:
    """
    Download an image from a URL and save it locally.
    
    Args:
        url: Image URL to download
        save_path: Local file path to save the image
        timeout: Request timeout in seconds
    
    Returns:
        bool: True if download successful, False otherwise
    """
    try:
        headers = {
            'User-Agent': 'MultimodalRAGBot/1.0 (Educational Project; Python/Requests)'
        }
        
        response = requests.get(url, timeout=timeout, headers=headers)
        response.raise_for_status()
        
        # Create directory if it doesn't exist
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        # Write image to file
        with open(save_path, 'wb') as f:
            f.write(response.content)
        
        return True
        
    except Exception as e:
        print(f"Failed to download image: {str(e)}")
        return False


def get_image_metadata(file_path: str) -> Dict[str, Any]:
    """
    Extract metadata from an image file.
    
    Args:
        file_path: Path to the image file
    
    Returns:
        Dict containing width, height, file_size
    """
    metadata = {
        'width': None,
        'height': None,
        'file_size': None
    }
    
    try:
        # Get file size
        if os.path.exists(file_path):
            metadata['file_size'] = os.path.getsize(file_path)
        
        # Try to get image dimensions using PIL
        try:
            from PIL import Image
            with Image.open(file_path) as img:
                metadata['width'], metadata['height'] = img.size
        except ImportError:
            pass  # PIL not installed
        except Exception:
            pass  # Could not read image
        
        return metadata
        
    except Exception as e:
        return metadata

# WIKIPEDIA IMAGE EXTRACTOR

class WikipediaImageExtractor:
    """
    Extract images from Wikipedia articles.
    
    Handles:
    - Fetching HTML
    - Parsing images
    - Filtering (skip icons, tiny images, duplicates)
    - Downloading images
    - Extracting metadata
    """
    
    def __init__(self, verbose: bool = True):
        """
        Initialize the image extractor.
        
        Args:
            verbose: Print progress messages
        """
        self.verbose = verbose
        self.headers = {
            'User-Agent': 'MultimodalRAGBot/1.0 (Educational Project; Python/Requests)'
        }
    
    
    def extract_and_save_images(
        self,
        article_url: str,
        document_id: int,
        session,
        max_images: int = 10
    ) -> int:
        """
        Extract images from Wikipedia article and save to database.
        
        Args:
            article_url: Wikipedia article URL
            document_id: Database document ID
            session: SQLAlchemy session
            max_images: Maximum number of images to save
        
        Returns:
            int: Number of images saved
        """
        if self.verbose:
            print("\n" + "="*80)
            print("STEP: EXTRACTING IMAGES FROM WIKIPEDIA")
            print("="*80)
        
        try:
            # Step 1: Fetch HTML
            html_content = self._fetch_html(article_url)
            if not html_content:
                return 0
            
            # Step 2: Parse images
            img_tags = self._parse_images(html_content)
            if not img_tags:
                if self.verbose:
                    print("  No images found")
                return 0
            
            # Step 3: Process and download images
            images_saved = self._process_images(
                img_tags=img_tags,
                document_id=document_id,
                session=session,
                max_images=max_images
            )
            
            # Step 4: Commit to database
            session.commit()
            
            if self.verbose:
                print(f"  Successfully saved {images_saved} images")
            
            return images_saved
            
        except Exception as e:
            if self.verbose:
                print(f"  Image extraction failed: {str(e)}")
                import traceback
                traceback.print_exc()
            return 0
    
    
    def _fetch_html(self, url: str) -> Optional[str]:
        """
        Fetch HTML content from Wikipedia URL.
        
        Args:
            url: Wikipedia article URL
        
        Returns:
            str: HTML content or None if failed
        """
        try:
            if self.verbose:
                print(f"  Fetching page HTML...")
            
            response = requests.get(
                url,
                headers=self.headers,
                timeout=10
            )
            response.raise_for_status()
            
            if self.verbose:
                print(f"  HTML fetched ({len(response.text):,} chars)")
            
            return response.text
            
        except Exception as e:
            if self.verbose:
                print(f"  Failed to fetch HTML: {str(e)}")
            return None
    
    
    def _parse_images(self, html_content: str) -> List:
        """
        Parse image tags from HTML.
        
        Args:
            html_content: Wikipedia HTML
        
        Returns:
            List of BeautifulSoup img tags
        """
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Find main content area (Wikipedia specific)
            content_div = soup.find('div', {'id': 'mw-content-text'})
            if not content_div:
                content_div = soup
            
            # Find images - skip UI elements
            img_tags = content_div.find_all('img', class_=lambda x: x != 'noviewer')
            
            if self.verbose:
                print(f"  Found {len(img_tags)} images in content")
            
            return img_tags
            
        except Exception as e:
            if self.verbose:
                print(f"  Failed to parse images: {str(e)}")
            return []
    
    
    def _process_images(
        self,
        img_tags: List,
        document_id: int,
        session,
        max_images: int
    ) -> int:
        """
        Process, download, and save images.
        
        Args:
            img_tags: List of BeautifulSoup img tags
            document_id: Database document ID
            session: SQLAlchemy session
            max_images: Maximum images to process
        
        Returns:
            int: Number of images saved
        """
        processed_urls = set()
        images_saved = 0
        
        for idx, img_tag in enumerate(img_tags):
            try:
                # Get image URL
                img_url = self._get_image_url(img_tag)
                if not img_url:
                    continue
                
                # Skip duplicates
                if img_url in processed_urls:
                    continue
                
                # Filter unwanted images
                if self._should_skip_image(img_url, img_tag):
                    continue
                
                processed_urls.add(img_url)
                
                # Download and save image
                if self._download_and_save_image(
                    img_url=img_url,
                    img_tag=img_tag,
                    document_id=document_id,
                    image_number=len(processed_urls),
                    session=session
                ):
                    images_saved += 1
                    
                    if self.verbose:
                        print(f" Saved image {images_saved}/{max_images}")
                
                # Check limit
                if images_saved >= max_images:
                    if self.verbose:
                        print(f" Reached limit of {max_images} images")
                    break
                    
            except Exception as e:
                if self.verbose:
                    print(f"   Failed to process image: {str(e)}")
                continue
        
        return images_saved
    
    
    def _get_image_url(self, img_tag) -> Optional[str]:
        """
        Extract and normalize image URL from img tag.
        
        Args:
            img_tag: BeautifulSoup img tag
        
        Returns:
            str: Absolute image URL or None
        """
        img_url = img_tag.get('src', '') or img_tag.get('data-src', '')
        
        if not img_url:
            return None
        
        # Make URL absolute
        if img_url.startswith('//'):
            img_url = 'https:' + img_url
        elif img_url.startswith('/'):
            img_url = 'https://en.wikipedia.org' + img_url
        
        return img_url
    
    
    def _should_skip_image(self, img_url: str, img_tag) -> bool:
        """
        Check if image should be skipped.
        
        Args:
            img_url: Image URL
            img_tag: BeautifulSoup img tag
        
        Returns:
            bool: True if should skip
        """
        # Import settings here to avoid circular import
        from backend.app.config import settings
        
        # Skip icons and UI elements
        skip_keywords = [
            'icon', 'logo', 'edit', 'question', 'magnify',
            'red_question', 'blue_check', 'lock', 'folder',
            'commons-logo', 'wikidata-logo'
        ]
        
        if any(keyword in img_url.lower() for keyword in skip_keywords):
            return True
        
        # Skip very small images (UI elements)
        width_attr = img_tag.get('width', '')
        if width_attr and str(width_attr).isdigit():
            if int(width_attr) < settings.width_attribute:  # Skip images smaller than threshold
                return True
        
        return False
    
    
    def _download_and_save_image(
        self,
        img_url: str,
        img_tag,
        document_id: int,
        image_number: int,
        session
    ) -> bool:
        """
        Download image and save to database.
        
        Args:
            img_url: Image URL
            img_tag: BeautifulSoup img tag
            document_id: Database document ID
            image_number: Sequential image number
            session: SQLAlchemy session
        
        Returns:
            bool: True if successful
        """
        # ✅ Import here to avoid circular import
        from backend.app.config import settings
        from backend.app.models.database import Image
        
        try:
            # Generate filename
            ext = os.path.splitext(img_url.split('?')[0])[1][:10] or '.jpg'
            if not ext.startswith('.'):
                ext = '.jpg'
            
            filename = f"doc_{document_id}_img_{image_number}{ext}"
            save_path = os.path.join(str(settings.images_dir), filename)
            
            if self.verbose:
                print(f"  Downloading: {os.path.basename(img_url)[:50]}...")
            
            # Download image using the utility function defined above
            if not download_image(img_url, save_path, timeout=settings.image_download_timeout):
                return False
            
            # Get image metadata using the utility function defined above
            width = None
            height = None
            file_size = None
            
            try:
                metadata = get_image_metadata(save_path)
                width = metadata.get('width')
                height = metadata.get('height')
                file_size = metadata.get('file_size')
            except Exception as e:
                if self.verbose:
                    print(f"  Could not get metadata: {str(e)}")
            
            # Get caption and alt text
            caption = self._extract_caption(img_tag)
            alt_text = img_tag.get('title', caption)
            
            # Save to database
            image = Image(
                document_id=document_id,
                image_url=img_url[:settings.image_url_limit],
                local_path=save_path,
                caption=caption[:settings.caption_limit] if caption else '',
                alt_text=alt_text[:settings.alt_text_limit] if alt_text else '',
                width=width,
                height=height,
                file_size=file_size
            )
            session.add(image)
            
            return True
            
        except Exception as e:
            if self.verbose:
                print(f"  Failed to download/save: {str(e)}")
            return False
    
    
    def _extract_caption(self, img_tag) -> str:
        """
        Extract caption from image tag or parent elements.
        
        Args:
            img_tag: BeautifulSoup img tag
        
        Returns:
            str: Caption text
        """
        # Try alt attribute first
        caption = img_tag.get('alt', '')
        
        # Try to find caption from parent figure element
        if not caption:
            parent_fig = img_tag.find_parent('figure')
            if parent_fig:
                figcaption = parent_fig.find('figcaption')
                if figcaption:
                    caption = figcaption.get_text(strip=True)
        
        return caption

# CONVENIENCE FUNCTION

def extract_wikipedia_images(
    article_url: str,
    document_id: int,
    session,
    max_images: int = 10,
    verbose: bool = True
) -> int:
    """
    Extract images from Wikipedia article (convenience function).
    
    Args:
        article_url: Wikipedia article URL
        document_id: Database document ID
        session: SQLAlchemy session
        max_images: Maximum images to extract
        verbose: Print progress
    
    Returns:
        int: Number of images saved
    """
    extractor = WikipediaImageExtractor(verbose=verbose)
    return extractor.extract_and_save_images(
        article_url=article_url,
        document_id=document_id,
        session=session,
        max_images=max_images
    )
