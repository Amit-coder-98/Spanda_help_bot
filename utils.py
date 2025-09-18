"""
Enhanced utility functions for Spanda Help Bot
Added support for JSON files for document upload
"""

import os
import io
import PyPDF2
import docx
from typing import List, Dict, Any, Optional
import streamlit as st
import re
from datetime import datetime
import hashlib
import json

# File type validation - UPDATED to include JSON
ALLOWED_EXTENSIONS = {'.pdf', '.txt', '.docx', '.doc', '.json'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

def validate_file_type(filename: str) -> bool:
    """Validate if file type is supported"""
    return any(filename.lower().endswith(ext) for ext in ALLOWED_EXTENSIONS)

def validate_file_size(file_obj) -> bool:
    """Validate file size"""
    if hasattr(file_obj, 'size'):
        return file_obj.size <= MAX_FILE_SIZE
    return True

def extract_text_from_pdf(file_obj) -> str:
    """Extract text from PDF file with better error handling"""
    try:
        pdf_reader = PyPDF2.PdfReader(file_obj)
        text = ""
        
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            try:
                text += page.extract_text() + "\n"
            except Exception as e:
                st.warning(f"Could not extract text from page {page_num + 1}: {str(e)}")
                continue
        
        return text.strip()
    except Exception as e:
        raise Exception(f"Error reading PDF: {str(e)}")

def extract_text_from_docx(file_obj) -> str:
    """Extract text from DOCX file"""
    try:
        doc = docx.Document(file_obj)
        text = ""
        
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        
        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text += cell.text + " "
                text += "\n"
        
        return text.strip()
    except Exception as e:
        raise Exception(f"Error reading DOCX: {str(e)}")

def extract_text_from_txt(file_obj) -> str:
    """Extract text from TXT file with encoding detection"""
    try:
        # Try different encodings
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        
        for encoding in encodings:
            try:
                file_obj.seek(0)
                content = file_obj.read()
                if isinstance(content, bytes):
                    text = content.decode(encoding)
                else:
                    text = str(content)
                return text.strip()
            except UnicodeDecodeError:
                continue
        
        raise Exception("Could not decode text file with any supported encoding")
    except Exception as e:
        raise Exception(f"Error reading TXT: {str(e)}")

def extract_text_from_json(file_obj) -> str:
    """Extract text from JSON file - handles multiple JSON structures"""
    try:
        file_obj.seek(0)
        data = json.load(file_obj)
        
        # Handle different JSON structures
        if isinstance(data, dict):
            # Look for common text fields
            text_fields = ['content', 'text', 'message', 'body', 'description', 'data']
            for field in text_fields:
                if field in data and isinstance(data[field], str):
                    return data[field]
            
            # If it's a dictionary of conversations/documents
            if 'conversations' in data:
                text = ""
                for conv in data['conversations']:
                    if isinstance(conv, dict) and 'content' in conv:
                        text += conv['content'] + "\n"
                return text
            
            # Fallback: extract all string values
            text = ""
            for key, value in data.items():
                if isinstance(value, str) and len(value) > 10:
                    text += f"{key}: {value}\n"
            return text
            
        elif isinstance(data, list):
            # Handle list of strings or objects
            text = ""
            for item in data:
                if isinstance(item, str):
                    text += item + "\n"
                elif isinstance(item, dict):
                    for key, value in item.items():
                        if isinstance(value, str) and len(value) > 10:
                            text += f"{value}\n"
            return text
        
        else:
            # Fallback for other types
            return str(data)
            
    except json.JSONDecodeError as e:
        raise Exception(f"Invalid JSON format: {str(e)}")
    except Exception as e:
        raise Exception(f"Error reading JSON: {str(e)}")

def process_uploaded_file(uploaded_file) -> List[str]:
    """Process uploaded file and return text chunks"""
    if not uploaded_file:
        return []
    
    # Validate file
    if not validate_file_type(uploaded_file.name):
        raise Exception("Unsupported file type. Please upload PDF, TXT, DOCX, or JSON files.")
    
    if not validate_file_size(uploaded_file):
        raise Exception("File size exceeds 10MB limit")
    
    # Extract text based on file type
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()
    
    try:
        if file_extension == '.pdf':
            text = extract_text_from_pdf(uploaded_file)
        elif file_extension in ['.docx', '.doc']:
            text = extract_text_from_docx(uploaded_file)
        elif file_extension == '.txt':
            text = extract_text_from_txt(uploaded_file)
        elif file_extension == '.json':
            text = extract_text_from_json(uploaded_file)
        else:
            raise Exception(f"Unsupported file type: {file_extension}")
        
        if not text or len(text.strip()) < 10:
            raise Exception("No readable text found in the file")
        
        # Clean and chunk the text
        cleaned_text = clean_text(text)
        chunks = chunk_text(cleaned_text)
        
        return chunks
    
    except Exception as e:
        raise Exception(f"File processing error: {str(e)}")

def clean_text(text: str) -> str:
    """Clean and normalize text"""
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', ' ', text)
    
    # Remove extra newlines
    text = re.sub(r'\n+', '\n', text)
    
    return text.strip()

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks"""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        if end < len(text):
            # Try to break at sentence boundary
            for i in range(end, start + chunk_size - overlap, -1):
                if text[i] in '.!?':
                    end = i + 1
                    break
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
    
    return chunks

def sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize metadata for vector storage"""
    sanitized = {}
    
    for key, value in metadata.items():
        # Convert to string if not already
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = str(value)
        elif isinstance(value, datetime):
            sanitized[key] = value.isoformat()
        elif isinstance(value, (list, tuple)):
            sanitized[key] = str(value)
        elif isinstance(value, dict):
            sanitized[key] = str(value)
        else:
            sanitized[key] = str(value)
    
    return sanitized

def generate_document_id(content: str, filename: str) -> str:
    """Generate unique document ID"""
    content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
    filename_hash = hashlib.md5(filename.encode()).hexdigest()[:8]
    timestamp = str(int(datetime.now().timestamp()))[-6:]
    
    return f"doc_{content_hash}_{filename_hash}_{timestamp}"

def format_response(response: str) -> str:
    """Format bot response for better display"""
    # Add spacing after periods
    response = re.sub(r'\.([A-Z])', r'. \1', response)
    
    # Format lists
    response = re.sub(r'\n(\d+\.)', r'\n\n\1', response)
    response = re.sub(r'\n(-)', r'\n\n-', response)
    
    return response.strip()

def get_file_info(uploaded_file) -> Dict[str, Any]:
    """Get file information"""
    return {
        'name': uploaded_file.name,
        'size': getattr(uploaded_file, 'size', 0),
        'type': uploaded_file.type if hasattr(uploaded_file, 'type') else 'unknown',
        'upload_time': datetime.now().isoformat()
    }
