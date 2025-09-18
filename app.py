"""
Spanda Help Bot - Simplified RAG Chatbot with Clean UI
Removed: Suggested questions, extra quick actions, feedback buttons
Fixed: Footer text visibility
"""

import streamlit as st
import os
from dotenv import load_dotenv
from groq import Groq
from typing import List, Dict, Any
from datetime import datetime
import time
import json

# Import custom modules
from utils import process_uploaded_file, chunk_text, validate_file_type, sanitize_metadata
from embeddings import EmbeddingManager, prepare_document_for_storage
from vector_store import VectorStore

# Load environment variables
load_dotenv()

# Initialize clients and components
@st.cache_resource
def initialize_components():
    client = Groq(api_key=os.getenv('GROQ_API_KEY'))
    vector_store = VectorStore()
    embedding_manager = EmbeddingManager()
    return client, vector_store, embedding_manager

client, vector_store, embedding_manager = initialize_components()

# Page configuration
st.set_page_config(
    page_title="Spanda Help Bot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS with better text visibility
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .chat-container {
        background: white;
        border-radius: 20px;
        padding: 20px;
        margin: 20px 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        max-height: 500px;
        overflow-y: auto;
    }
    
    .user-message {
        background: #2563eb;
        color: white;
        padding: 15px 20px;
        border-radius: 20px 20px 5px 20px;
        margin: 10px 0 10px auto;
        max-width: 80%;
        word-wrap: break-word;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
        font-size: 16px;
        line-height: 1.4;
        text-shadow: none;
    }
    
    .bot-message {
        background: #1f2937;
        color: white;
        padding: 15px 20px;
        border-radius: 20px 20px 20px 5px;
        margin: 10px auto 10px 0;
        max-width: 80%;
        word-wrap: break-word;
        box-shadow: 0 4px 12px rgba(31, 41, 55, 0.3);
        font-size: 16px;
        line-height: 1.4;
        text-shadow: none;
    }
    
    .welcome-card {
        background: white;
        border-radius: 15px;
        padding: 40px;
        text-align: center;
        margin: 40px 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
    }
    
    .welcome-card h1 {
        color: #1f2937;
        margin-bottom: 20px;
        font-size: 2.5rem;
    }
    
    .welcome-card p {
        color: #4b5563;
        font-size: 18px;
        line-height: 1.6;
        margin-bottom: 15px;
    }
    
    .typing-indicator {
        background: #f3f4f6;
        border: 2px solid #e5e7eb;
        border-radius: 20px;
        padding: 15px 20px;
        margin: 10px auto 10px 0;
        max-width: 100px;
        animation: pulse 1.5s infinite;
        color: #6b7280;
    }
    
    @keyframes pulse {
        0% { opacity: 0.6; }
        50% { opacity: 1; }
        100% { opacity: 0.6; }
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: rgba(255, 255, 255, 0.95) !important;
    }
    
    /* Input field styling */
    .stTextInput input {
        border-radius: 25px !important;
        border: 2px solid #e5e7eb !important;
        padding: 12px 20px !important;
        font-size: 16px !important;
    }
    
    .stTextInput input:focus {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1) !important;
    }
    
    /* Button styling */
    .stButton button {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        transition: all 0.2s !important;
    }
    
    .stButton button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 5px 15px rgba(245, 158, 11, 0.4) !important;
    }

    /* Footer styling - Fixed visibility */
    .footer-text {
        color: #ffffff !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
        font-weight: 500;
    }
    
    .footer-subtext {
        color: #e5e7eb !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_started" not in st.session_state:
    st.session_state.conversation_started = False

# Sidebar - Simplified (only New Conversation and file upload)
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px;">
        <h2 style="color: #2563eb; margin: 0;">🤖 Spanda Help Bot</h2>
        <p style="color: #6b7280; margin: 10px 0;">Your intelligent company assistant</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Only keep New Conversation button
    st.markdown("**⚡ Quick Actions:**")
    if st.button("🆕 New Conversation"):
        st.session_state.messages = []
        st.session_state.conversation_started = False
        st.rerun()
    
    st.markdown("---")
    
    # File upload with JSON support
    st.markdown("**📄 Knowledge Base Management**")
    
    uploaded_file = st.file_uploader(
        "Upload document", 
        type=['pdf', 'txt', 'docx', 'json'],
        accept_multiple_files=False,
        help="Supported formats: PDF, TXT, DOCX, JSON"
    )
    
    if uploaded_file:
        if validate_file_type(uploaded_file.name):
            with st.spinner("🔄 Processing document..."):
                try:
                    text_chunks = process_uploaded_file(uploaded_file)
                    if text_chunks:
                        documents = []
                        for i, chunk in enumerate(text_chunks):
                            doc = prepare_document_for_storage(
                                chunk, 
                                uploaded_file.name, 
                                {"chunk_id": i, "upload_time": datetime.now().isoformat()}
                            )
                            documents.append(doc)
                        
                        vector_store.add_documents(documents)
                        st.success(f"✅ Successfully processed {uploaded_file.name}!")
                        st.info(f"📊 Added {len(text_chunks)} text chunks to knowledge base")
                    else:
                        st.error("❌ No text content found in the file")
                except Exception as e:
                    st.error(f"❌ Processing error: {str(e)}")
        else:
            st.error("❌ Unsupported file format. Please use PDF, TXT, DOCX, or JSON files.")
    
    # Statistics
    st.markdown("---")
    st.markdown("**📊 Bot Statistics**")
    try:
        stats = vector_store.get_index_stats()
        if stats:
            st.metric("📚 Documents", stats.get('total_vector_count', 0))
            st.metric("💾 Storage", f"{stats.get('index_fullness', 0):.1%}")
    except:
        st.info("Stats loading...")

# Main content area
if not st.session_state.conversation_started:
    # Welcome screen - Simplified (no suggested questions)
    st.markdown("""
    <div class="welcome-card">
        <h1>🤖 Welcome to Spanda Help Bot</h1>
        <p style="font-size: 20px; color: #4b5563; margin: 30px 0; font-weight: 500;">
            I'm your intelligent company assistant, ready to help with any questions about Spanda!
        </p>
        <p style="color: #6b7280; font-size: 16px;">
            Ask me about policies, procedures, team information, or anything else you need to know.
        </p>
        <p style="color: #9ca3af; font-size: 14px; margin-top: 30px;">
            💬 Simply type your question below to get started
        </p>
    </div>
    """, unsafe_allow_html=True)

else:
    # Chat interface - No feedback buttons
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    # Display conversation without thumbs up/down buttons
    for i, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            st.markdown(f'<div class="user-message"><strong>You:</strong><br>{message["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="bot-message"><strong>🤖 Spanda Bot:</strong><br>{message["content"]}</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# Enhanced chat input function
def get_rag_response(query: str) -> str:
    """Generate response using RAG system with better error handling"""
    try:
        # Create query embedding
        query_embedding = embedding_manager.create_embedding(query)
        
        if query_embedding:
            # Search for relevant documents
            search_results = vector_store.similarity_search(query_embedding, k=3)
            
            if search_results and len(search_results) > 0:
                # Extract context from search results
                context = "\n".join([doc.get('content', '') for doc in search_results if doc.get('content')])
                
                if context.strip():
                    # Create enhanced prompt
                    prompt = f"""
                    You are Spanda Help Bot, a helpful and friendly assistant for Spanda company employees.
                    Use the following context to answer the user's question accurately and helpfully.
                    If the context doesn't contain relevant information, provide a helpful general response 
                    and suggest they contact the appropriate team or HR.
                    
                    Keep your response clear, concise, and professional.
                    
                    Context: {context}
                    
                    User Question: {query}
                    
                    Response:
                    """
                    
                    # Get response from Groq
                    response = client.chat.completions.create(
                        model="meta-llama/llama-4-maverick-17b-128e-instruct",
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=500,
                        temperature=0.7
                    )
                    
                    return response.choices[0].message.content
        
        # Fallback response when no context is found
        return f"""I don't have specific information about "{query}" in my current knowledge base. 

For the most accurate and up-to-date information, I recommend:
• Contacting your team lead or manager
• Checking the company intranet or handbook  
• Reaching out to HR at hr@spanda.com
• For IT issues, contact the IT support team

Is there anything else I can help you with?"""
    
    except Exception as e:
        return f"""I'm having trouble processing your request right now. This might be a temporary issue.

Please try:
• Rephrasing your question
• Checking your internet connection
• Contacting IT support if the problem persists

Error details: {str(e)}"""

# Chat input area
with st.container():
    col1, col2 = st.columns([6, 1])
    
    with col1:
        user_input = st.text_input(
            "", 
            key="user_input",
            placeholder="💬 Ask me anything about Spanda...",
            label_visibility="collapsed"
        )
    
    with col2:
        send_button = st.button("Send 🚀", type="primary", use_container_width=True)

    if send_button and user_input.strip():
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input.strip()})
        st.session_state.conversation_started = True
        
        # Show enhanced typing indicator
        with st.spinner("🤖 Spanda Bot is thinking..."):
            response = get_rag_response(user_input.strip())
            time.sleep(1)  # Simulate thinking time for better UX
        
        # Add bot response
        st.session_state.messages.append({"role": "assistant", "content": response})
        
        # Clear input and rerun
        st.rerun()

# Fixed footer with better visibility
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 25px; background: rgba(255,255,255,0.1); border-radius: 15px; margin: 20px 0;">
    <p class="footer-text" style="color: #ffffff; margin: 0; font-size: 16px; font-weight: 600; text-shadow: 2px 2px 4px rgba(0,0,0,0.7);">
        Built with ❤️ by <strong>Spanda Team</strong> | Powered by AI & Machine Learning
    </p>
    <p class="footer-subtext" style="color: #e5e7eb; margin: 8px 0 0 0; font-size: 14px; text-shadow: 1px 1px 3px rgba(0,0,0,0.6);">
        🔒 Your conversations are secure and confidential
    </p>
</div>
""", unsafe_allow_html=True)
