"""
Streamlit Frontend - Multimodal RAG Chatbot

"""

import streamlit as st
import requests
import json
from datetime import datetime
from typing import Dict, Any, List
import pandas as pd
from PIL import Image as PILImage
import os

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Multimodal RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CONFIGURATION

# Backend API URL
API_URL = os.getenv("API_URL", "http://localhost:8000")

# CUSTOM CSS

st.markdown("""
<style>
    /* Main chat container */
    .main {
        background-color: #f5f5f5;
    }
    
    /* Smooth animations */
    @keyframes slideInFromLeft {
        0% {
            transform: translateX(-100%);
            opacity: 0;
        }
        100% {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideInFromRight {
        0% {
            transform: translateX(100%);
            opacity: 0;
        }
        100% {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes pulse {
        0%, 100% {
            transform: scale(1);
        }
        50% {
            transform: scale(1.05);
        }
    }
    
    /* User message bubble */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 15px;
        border-radius: 15px;
        margin: 10px 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        animation: slideInFromRight 0.4s ease-out;
    }
    
    /* Assistant message bubble */
    .assistant-message {
        background: white;
        color: black;
        padding: 15px;
        border-radius: 15px;
        margin: 10px 0;
        max-width: 80%;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        animation: slideInFromLeft 0.4s ease-out;
    }
    
    /* Metadata box */
    .metadata-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 10px;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin-top: 10px;
        font-size: 0.9em;
        animation: fadeIn 0.5s ease-out;
    }
    
    /* Source badge */
    .source-badge {
        display: inline-block;
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        color: #1565c0;
        padding: 5px 12px;
        border-radius: 20px;
        margin: 5px;
        font-size: 0.85em;
        font-weight: 500;
        transition: all 0.3s ease;
        animation: fadeIn 0.6s ease-out;
    }
    
    .source-badge:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.15);
    }
    
    /* Button hover effects */
    .stButton>button {
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Image gallery */
    .image-gallery {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin: 10px 0;
    }
    
    /* Fade in for images */
    img {
        animation: fadeIn 0.6s ease-out;
        transition: transform 0.3s ease;
    }
    
    img:hover {
        transform: scale(1.05);
    }
    
    /* Loading animation */
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    /* Smooth transitions for all elements */
    * {
        transition: opacity 0.3s ease, transform 0.3s ease;
    }
</style>
""", unsafe_allow_html=True)

# SESSION STATE INITIALIZATION

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# API FUNCTIONS

def call_rag_api(
    query: str,
    top_k: int = 5,
    include_images: bool = True,
    include_tables: bool = True
) -> Dict[str, Any]:
    """
    Call the RAG API backend.
    
    Args:
        query: User's question
        top_k: Number of chunks to retrieve
        include_images: Include images in response
        include_tables: Include tables in response
    
    Returns:
        API response dict
    """
    try:
        response = requests.post(
            f"{API_URL}/api/query",
            json={
                "query": query,
                "top_k": top_k,
                "include_images": include_images,
                "include_tables": include_tables
            },
            timeout=60
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            return {
                "error": f"API Error: {response.status_code}",
                "detail": response.text
            }
    
    except requests.exceptions.ConnectionError:
        return {
            "error": "Cannot connect to backend API",
            "detail": f"Make sure the backend is running at {API_URL}"
        }
    except Exception as e:
        return {
            "error": "Request failed",
            "detail": str(e)
        }


def get_api_health() -> Dict[str, Any]:
    """Check API health status"""
    try:
        response = requests.get(f"{API_URL}/api/health", timeout=5)
        if response.status_code == 200:
            return response.json()
        return {"status": "unhealthy"}
    except:
        return {"status": "offline"}


def get_system_stats() -> Dict[str, Any]:
    """Get system statistics"""
    try:
        response = requests.get(f"{API_URL}/api/stats", timeout=5)
        if response.status_code == 200:
            return response.json()
        return {}
    except:
        return {}


# UI COMPONENTS

def display_user_message(message: str):
    """Display user message bubble"""
    st.markdown(
        f'<div class="user-message">💬 <strong>You:</strong><br>{message}</div>',
        unsafe_allow_html=True
    )


def display_assistant_message(response: Dict[str, Any]):
    """Display assistant message with multimodal content - all at once"""
    
    # Error handling
    if "error" in response:
        st.error(f"❌ {response['error']}")
        if "detail" in response:
            st.caption(response['detail'])
        return
    
    # Use a single container to render everything together
    message_container = st.container()
    
    with message_container:
        # Main answer section
        st.markdown("🤖 **Assistant:**")
        
        # Answer text
        answer = response.get('answer', 'No answer generated')
        st.markdown(answer)
        
        # Only show multimodal content if present
        has_images = bool(response.get('images', []))
        has_tables = bool(response.get('tables', []))
        
        if has_images or has_tables:
            st.markdown("---")
        
        # Display images - load all together
        images = response.get('images', [])
        if images:
            st.markdown(f"🖼️ **Images ({len(images)})**")
            
            # Pre-load all image paths
            valid_images = []
            for img in images:
                img_path = img.get('local_path')
                if img_path and os.path.exists(img_path):
                    valid_images.append(img)
            
            if valid_images:
                # Create columns for image gallery
                cols = st.columns(min(len(valid_images), 3))
                for idx, img in enumerate(valid_images):
                    with cols[idx % 3]:
                        img_path = img.get('local_path')
                        caption = img.get('caption', 'Image')
                        try:
                            # Load image without lazy loading
                            st.image(img_path, caption=caption, width='stretch')
                        except Exception as e:
                            st.caption(f"📷 {caption}")
            
            st.markdown("---")
        
        # Display tables
        tables = response.get('tables', [])
        if tables:
            st.markdown(f"📊 **Tables ({len(tables)})**")
            
            for idx, tbl in enumerate(tables):
                caption = tbl.get('caption', f'Table {idx + 1}')
                st.markdown(f"**{caption}**")
                
                # Get table data
                table_data = tbl.get('table_data', {})
                headers = table_data.get('headers', [])
                rows = table_data.get('rows', [])
                
                if headers and rows:
                    # Create DataFrame
                    df = pd.DataFrame(rows, columns=headers)
                    
                    # Display as interactive table
                    st.dataframe(
                        df,
                        width='stretch',
                        hide_index=True
                    )
                else:
                    st.caption("(No data available)")
            
            st.markdown("---")
        
        # Metadata section
        metadata = response.get('metadata', {})
        if metadata:
            # Create metadata display
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "⚡ Response Time",
                    f"{metadata.get('latency_ms', 0)}ms"
                )
            
            with col2:
                st.metric(
                    "🔢 Tokens Used",
                    metadata.get('tokens_used', 0)
                )
            
            with col3:
                st.metric(
                    "📚 Chunks Used",
                    metadata.get('num_chunks_used', 0)
                )
            
            # Sources
            sources = metadata.get('sources', [])
            if sources:
                st.markdown("**📖 Sources:**")
                for source in sources:
                    st.markdown(
                        f'<span class="source-badge">{source}</span>',
                        unsafe_allow_html=True
                    )
        
        # Retrieved chunks (expandable)
        chunks = response.get('retrieved_chunks', [])
        if chunks:
            with st.expander(f"📄 View Retrieved Chunks ({len(chunks)})"):
                for idx, chunk in enumerate(chunks):
                    st.markdown(f"**Chunk {idx + 1}** (Score: {chunk.get('similarity_score', 0):.3f})")
                    st.markdown(f"*Source: {chunk.get('document_title', 'Unknown')}*")
                    st.text(chunk.get('chunk_text', '')[:300] + "...")
                    if idx < len(chunks) - 1:
                        st.markdown("---")

# SIDEBAR

def render_sidebar():
    """Render sidebar with settings and info"""
    
    with st.sidebar:
        st.title("⚙️ Settings")
        
        # API Health Check
        health = get_api_health()
        status = health.get('status', 'offline')
        
        if status == 'healthy':
            st.success("✅ Backend: Online")
        elif status == 'unhealthy':
            st.warning("⚠️ Backend: Unhealthy")
        else:
            st.error("❌ Backend: Offline")
        
        st.markdown("---")
        
        # Query Settings
        st.subheader("🔍 Query Settings")
        
        top_k = st.slider(
            "Number of results (top_k)",
            min_value=1,
            max_value=10,
            value=5,
            help="How many chunks to retrieve"
        )
        
        include_images = st.checkbox(
            "Include images",
            value=True,
            help="Show images in responses"
        )
        
        include_tables = st.checkbox(
            "Include tables",
            value=True,
            help="Show tables in responses"
        )
        
        st.markdown("---")
        
        # System Stats
        st.subheader("📊 System Stats")
        stats = get_system_stats()
        
        if stats:
            st.metric("Documents", stats.get('total_documents', 0))
            st.metric("Chunks", stats.get('total_chunks', 0))
            st.metric("Images", stats.get('total_images', 0))
            st.metric("Tables", stats.get('total_tables', 0))
            
            st.caption(f"Model: {stats.get('llm_model', 'N/A')}")
        
        st.markdown("---")
        
        # Clear Chat Button
        if st.button("🗑️ Clear Chat", width='stretch'):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()
        
        # About
        st.markdown("---")
        st.caption("🤖 Multimodal RAG Chatbot")
        st.caption("Built with Streamlit + FastAPI")
        st.caption(f"API: {API_URL}")
        
        return {
            'top_k': top_k,
            'include_images': include_images,
            'include_tables': include_tables
        }


# MAIN APP

def main():
    """Main application"""
    
    # Title
    st.title("🤖 Multimodal RAG Chatbot")
    st.caption("Ask questions about Wikipedia articles - Get text, images, and tables!")
    
    # Render sidebar and get settings
    settings = render_sidebar()
    
    # Check backend status
    health = get_api_health()
    if health.get('status') == 'offline':
        st.error(f"""
         **Cannot connect to backend API**
        
        Make sure the backend is running:
        ```bash
        python backend/main.py
        ```
        
        Expected URL: {API_URL}
        """)
        return
    
    # Chat container
    chat_container = st.container()
    
    # Display chat history - each message fully renders before next
    with chat_container:
        for message in st.session_state.messages:
            if message['role'] == 'user':
                display_user_message(message['content'])
            else:
                display_assistant_message(message['content'])
    
    # Input area (fixed at bottom)
    st.markdown("---")
    
    # Use form to handle Enter key properly
    with st.form(key='query_form', clear_on_submit=False):
        # Create columns for input
        col1, col2 = st.columns([6, 1])
        
        with col1:
            user_query = st.text_input(
                "💬 Ask a question:",
                placeholder="e.g., What is ICC Champions Trophy 2025?",
                key="user_input_form",
                label_visibility="collapsed"
            )
        
        with col2:
            send_button = st.form_submit_button("Send 📤", width='stretch')
    
    # Example questions (outside form)
    st.caption("💡 **Try these questions:**")
    example_cols = st.columns(3)
    
    example_query = None
    
    with example_cols[0]:
        if st.button("🏏 Rohit Sharma centuries", width='stretch', key='ex1'):
            example_query = "How many centuries does Rohit Sharma have?"
    
    with example_cols[1]:
        if st.button("🏛️ Where is Taj Mahal?", width='stretch', key='ex2'):
            example_query = "Where is Taj Mahal?"
    
    with example_cols[2]:
        if st.button("🏅 About Olympics", width='stretch', key='ex3'):
            example_query = "Tell me about the Olympics"
    
    # If example button clicked, use that query and trigger send
    if example_query:
        user_query = example_query
        send_button = True
    
    # Process query
    if send_button and user_query:
        # Add user message to history
        st.session_state.messages.append({
            'role': 'user',
            'content': user_query
        })
        
        # Show loading with progress
        with st.spinner(" Searching knowledge base and generating answer..."):
            # Call API - this blocks until complete response
            response = call_rag_api(
                query=user_query,
                top_k=settings['top_k'],
                include_images=settings['include_images'],
                include_tables=settings['include_tables']
            )
        
        # Only add to history and display after complete response
        if response:
            # Add assistant response to history
            st.session_state.messages.append({
                'role': 'assistant',
                'content': response
            })
            
            # Rerun to display new messages (everything loads together)
            st.rerun()


# RUN APP

if __name__ == "__main__":
    main()