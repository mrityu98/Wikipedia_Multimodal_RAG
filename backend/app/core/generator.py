"""
Generator - Creates answers using retrieved context and GPT

"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from openai import OpenAI

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from backend.app.config import settings

# GENERATOR CLASS

class Generator:
    """
    Generates answers using GPT with retrieved context.
    
    HOW IT WORKS:
    1. Takes user query
    2. Takes retrieved context (chunks, images, tables)
    3. Creates prompt for GPT
    4. GPT generates answer
    5. Formats response with sources
    
    ANALOGY:
    Like a professional writer:
    - Gets research materials (context)
    - Writes a clear answer (generation)
    - Cites sources (attribution)
    - Adds visuals (images, tables)
    """
    
    def __init__(self):
        """Initialize generator with OpenAI client."""
        print(" Initializing Generator...")
        
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.max_tokens
        
        print(f" Generator initialized!")
        print(f"   Model: {self.model}")
        print(f"   Temperature: {self.temperature}")
    
    
    def generate_answer(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate an answer using GPT with context.
        
        Takes user query and context, generates answer.
        
        Args:
            query: User's question
            context: Retrieved context (formatted chunks)
            system_prompt: Optional custom system prompt
        
        Returns:
            Dict with:
                - answer: Generated answer text
                - model: Model used
                - tokens_used: Token count
                - finish_reason: Why generation stopped
        
        """
        # Default system prompt
        if system_prompt is None:
            system_prompt = self._create_default_system_prompt()
        
        # Create user prompt
        user_prompt = self._create_user_prompt(query, context)
        
        print(f"\n✨ Generating answer for: '{query}'")
        print(f"   Context length: {len(context)} characters")
        
        try:
            # Call GPT
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            # Extract answer
            answer = response.choices[0].message.content
            
            # Get token usage
            tokens_used = response.usage.total_tokens
            
            print(f"   Answer generated!")
            print(f"   Tokens used: {tokens_used}")
            print(f"   Answer length: {len(answer)} characters")
            
            return {
                'answer': answer,
                'model': self.model,
                'tokens_used': tokens_used,
                'finish_reason': response.choices[0].finish_reason
            }
            
        except Exception as e:
            print(f"  Error generating answer: {str(e)}")
            raise
    
    
    def generate_with_multimodal(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        images: List[Dict[str, Any]],
        tables: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generate answer with multimodal context (text + images + tables).
        
        Creates rich answer that references images and tables.
        
        Args:
            query: User's question
            chunks: Retrieved text chunks
            images: Related images
            tables: Related tables
        
        Returns:
            Dict with:
                - answer: Generated answer
                - images: Images to display
                - tables: Tables to display
                - sources: Source documents
                - metadata: Generation metadata
        
        """
        print(f"\n Generating multimodal answer for: '{query}'")
        
        # Format context from chunks
        context = self._format_chunks_context(chunks)
        
        # Add image references to context
        if images:
            image_context = self._format_images_context(images)
            context += f"\n\n{image_context}"
        
        # Add table references to context
        if tables:
            table_context = self._format_tables_context(tables)
            context += f"\n\n{table_context}"
        
        # Create enhanced system prompt
        system_prompt = self._create_multimodal_system_prompt()
        
        # Generate answer
        generation_result = self.generate_answer(query, context, system_prompt)
        
        # Collect sources
        sources = list(set(chunk['document_title'] for chunk in chunks))
        
        # Format response
        return {
            'answer': generation_result['answer'],
            'images': images[:3] if images else [],  # Top 3 images
            'tables': tables[:2] if tables else [],   # Top 2 tables
            'sources': sources,
            'metadata': {
                'model': generation_result['model'],
                'tokens_used': generation_result['tokens_used'],
                'num_chunks': len(chunks),
                'num_images': len(images),
                'num_tables': len(tables)
            }
        }
    
    
    def _create_default_system_prompt(self) -> str:
        """Create default system prompt for GPT."""
        return """You are a helpful AI assistant that answers questions based on provided context from Wikipedia articles.

Guidelines:
1. Answer based ONLY on the provided context
2. If the context doesn't contain enough information, say so
3. Be concise but comprehensive
4. Use clear, simple language
5. Cite sources when referencing specific information
6. If multiple sources say different things, mention both views

Remember: Your knowledge cutoff doesn't matter - answer from the provided context only."""
    
    
    def _create_multimodal_system_prompt(self) -> str:
        """Create system prompt for multimodal responses."""
        return """You are a helpful AI assistant that creates rich, multimodal answers using text, images, and tables.

Guidelines:
1. Answer based on the provided context
2. Reference images when relevant: "[See Image: Python logo]"
3. Reference tables when relevant: "[See Table: Version history]"
4. Explain visual elements briefly
5. Make the answer engaging and well-structured
6. Use markdown formatting for better readability

Available content:
- Text context from Wikipedia articles
- Images with captions
- Tables with structured data

Create a comprehensive, visually-enhanced answer!"""
    
    
    def _create_user_prompt(self, query: str, context: str) -> str:
        """Create user prompt with query and context."""
        return f"""Context from Wikipedia:
{context}

Question: {query}

Please provide a clear, accurate answer based on the context above."""
    
    
    def _format_chunks_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Format chunks into context string."""
        if not chunks:
            return "No context available."
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            part = f"[Source {i}: {chunk['document_title']}]\n{chunk['chunk_text']}\n"
            context_parts.append(part)
        
        return "\n".join(context_parts)
    
    
    def _format_images_context(self, images: List[Dict[str, Any]]) -> str:
        """Format images into context description."""
        if not images:
            return ""
        
        image_parts = ["Available Images:"]
        for i, img in enumerate(images, 1):
            caption = img.get('caption', 'No caption')
            image_parts.append(f"  Image {i}: {caption}")
        
        return "\n".join(image_parts)
    
    
    def _format_tables_context(self, tables: List[Dict[str, Any]]) -> str:
        """Format tables into context description."""
        if not tables:
            return ""
        
        table_parts = ["Available Tables:"]
        for i, tbl in enumerate(tables, 1):
            caption = tbl.get('caption', f"Table {i}")
            rows = tbl.get('num_rows', 0)
            cols = tbl.get('num_columns', 0)
            table_parts.append(f"  Table {i}: {caption} ({rows} rows × {cols} columns)")
            
            # Include table data preview
            table_data = tbl.get('table_data', {})
            if table_data:
                headers = table_data.get('headers', [])
                if headers:
                    table_parts.append(f"    Columns: {', '.join(headers)}")
        
        return "\n".join(table_parts)

# HELPER FUNCTIONS

def create_generator() -> Generator:
    """
    Factory function to create a generator instance.
    
    Usage:
        >>> generator = create_generator()
        >>> result = generator.generate_answer(query, context)
    """
    return Generator()

# TESTING AND EXAMPLES

if __name__ == "__main__":
    """
    Test the generator
    
    Run: python backend/app/core/generator.py
    """
    print("=" * 70)
    print("🧪 TESTING GENERATOR")
    print("=" * 70)
    
    try:
        # Initialize generator
        print("\n1️  Initializing Generator...")
        generator = Generator()
        
        # Test data
        test_query = "What is Python programming?"
        test_context = """[Source 1: Python (programming language)]
Python is a high-level, interpreted, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation. Python is dynamically typed and garbage-collected.

[Source 2: History of Python]
Python was created by Guido van Rossum and first released in 1991. Python 2.0 was released in 2000. Python 3.0, released in 2008, was a major revision that is not completely backward-compatible with earlier versions."""
        
        # Test basic generation
        print("\n2️ Testing basic answer generation...")
        result = generator.generate_answer(test_query, test_context)
        
        print(f"\n  Generated Answer:")
        print(f"   {'-' * 66}")
        print(f"   {result['answer']}")
        print(f"   {'-' * 66}")
        print(f"\n   Metadata:")
        print(f"   - Model: {result['model']}")
        print(f"   - Tokens used: {result['tokens_used']}")
        print(f"   - Finish reason: {result['finish_reason']}")
        
        # Test multimodal generation
        print("\n3️  Testing multimodal generation...")
        
        test_chunks = [
            {
                'chunk_text': 'Python is a high-level programming language.',
                'document_title': 'Python (programming language)',
                'similarity_score': 0.95
            }
        ]
        
        test_images = [
            {
                'caption': 'Python programming language logo',
                'local_path': 'data/images/python_logo.png'
            }
        ]
        
        test_tables = [
            {
                'caption': 'Python version history',
                'table_data': {
                    'headers': ['Version', 'Date'],
                    'rows': [['3.12', '2023-10-02'], ['3.11', '2022-10-24']]
                },
                'num_rows': 2,
                'num_columns': 2
            }
        ]
        
        multimodal_result = generator.generate_with_multimodal(
            "What are recent Python versions?",
            test_chunks,
            test_images,
            test_tables
        )
        
        print(f"\n   Multimodal Answer:")
        print(f"   {'-' * 66}")
        print(f"   {multimodal_result['answer']}")
        print(f"   {'-' * 66}")
        print(f"\n   Multimodal Metadata:")
        print(f"   - Images included: {len(multimodal_result['images'])}")
        print(f"   - Tables included: {len(multimodal_result['tables'])}")
        print(f"   - Sources: {', '.join(multimodal_result['sources'])}")
        print(f"   - Tokens used: {multimodal_result['metadata']['tokens_used']}")
        
        print("\n" + "=" * 70)
        print(" GENERATOR TESTS COMPLETED!")
        print("=" * 70)
        print("\n Generator is ready to create amazing answers!")
        
    except Exception as e:
        print("\n" + "=" * 70)
        print(f" ERROR: {str(e)}")
        print("=" * 70)
        print("\n Make sure:")
        print("   1. OPENAI_API_KEY is set in .env file")
        print("   2. You have internet connection")
        print("   3. Your OpenAI account has credits")