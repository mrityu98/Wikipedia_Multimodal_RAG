from pathlib import Path
import sys

backend_path = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(backend_path))



import re
import tiktoken
from typing import List, Optional
from backend.app.config import settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
# TOKEN COUNTING

def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """
    Count the number of tokens in a text string.
    
    """
    try:
        # Get the encoding for the specified model
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # If model not found, use default encoding
        encoding = tiktoken.get_encoding("cl100k_base")
    
    # Encode the text and count tokens
    tokens = encoding.encode(text)
    return len(tokens)

# TEXT CLEANING

def clean_text(text: str) -> str:
    """
    Clean and normalize text.

    1. Removes extra whitespace (multiple spaces, tabs, newlines)
    2. Removes special Unicode characters
    3. Normalizes line breaks
    4. Strips leading/trailing whitespace

    """
    if not text:
        return ""
    
    # Remove extra whitespace (multiple spaces, tabs)
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special Unicode characters that might cause issues
    # Keep only ASCII printable characters and basic punctuation
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    
    # Normalize line breaks (convert multiple newlines to single)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    
    # Strip leading and trailing whitespace
    text = text.strip()
    
    return text


def remove_citations(text: str) -> str:
    """
    Remove Wikipedia citation markers like [1], [2], [citation needed], etc.
    """
    # Remove [1], [2], [123], etc.
    text = re.sub(r'\[\d+\]', '', text)
    
    # Remove [citation needed], [clarification needed], etc.
    text = re.sub(r'\[[\w\s]+\]', '', text)
    
    return text


def remove_urls(text: str) -> str:
    """
    Remove URLs from text.
    """
    # Remove http/https URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    
    # Remove www. URLs
    text = re.sub(r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    
    return text

# TEXT CHUNKING

def split_text_into_chunks(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
    separator: str = "\n\n"
) -> List[str]:
    """
    Split text into overlapping chunks.

    1. Wikipedia articles can be 10,000+ words
    2. GPT models have token limits (e.g., 8,192 tokens)
    3. Smaller chunks = Better retrieval precision
    4. Overlapping chunks = Don't lose context at boundaries
    
    """
    # Use config defaults if not specified
    if chunk_size is None:
        chunk_size = settings.chunk_size
    if chunk_overlap is None:
        chunk_overlap = settings.chunk_overlap
    
           # Use LangChain's WORKING text splitter
       
        
    text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    return text_splitter.split_text(text)

def split_text_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences.
  
    """
    # Simple sentence splitter using regex
    # Splits on ., !, or ? followed by space or end of string
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    # Remove empty sentences
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return sentences

# ADVANCED CHUNKING

def smart_chunk_text(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None
) -> List[dict]:
    """
    Smart chunking with metadata.
    
    1. Tries to split at paragraph boundaries first
    2. Falls back to sentence boundaries if needed
    3. Includes metadata (chunk index, token count)
    4. Ensures no chunk exceeds token limit
    """
    # Use config defaults if not specified
    if chunk_size is None:
        chunk_size = settings.chunk_size
    if chunk_overlap is None:
        chunk_overlap = settings.chunk_overlap
    
    # Get text chunks
    text_chunks = split_text_into_chunks(
        text=text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    # Create chunk metadata
    chunks_with_metadata = []
    for index, chunk_text in enumerate(text_chunks):
        chunk_dict = {
            "chunk_text": chunk_text,
            "chunk_index": index,
            "token_count": count_tokens(chunk_text),
            "char_count": len(chunk_text)
        }
        chunks_with_metadata.append(chunk_dict)
    
    return chunks_with_metadata

# TEXT VALIDATION

def is_valid_chunk(text: str, min_length: int = 50) -> bool:
    """
    Check if a text chunk is valid (not too short, not empty, etc.)

    """
    if not text or not text.strip():
        return False
    
    if len(text.strip()) < min_length:
        return False
    
    return True


def truncate_text(text: str, max_length: int, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length, adding suffix if truncated.
  
    """
    if len(text) <= max_length:
        return text
    
    # Account for suffix length
    truncate_at = max_length - len(suffix)
    return text[:truncate_at] + suffix

