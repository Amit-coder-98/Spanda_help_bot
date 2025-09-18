"""
Enhanced Vector Store for Spanda Help Bot with improved search and caching
"""

import os
import pinecone
from pinecone import Pinecone
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime
import json
import hashlib
import streamlit as st

class VectorStore:
    def __init__(self):
        self.pc = None
        self.index = None
        self.index_name = "spanda-help-bot"
        self.dimension = 384  # For sentence-transformers/all-MiniLM-L6-v2
        self.initialize_pinecone()
    
    def initialize_pinecone(self):
        """Initialize Pinecone client and index"""
        try:
            api_key = os.getenv('PINECONE_API_KEY')
            if not api_key:
                st.error("❌ Pinecone API key not found in environment variables")
                return
            
            self.pc = Pinecone(api_key=api_key)
            
            # Check if index exists
            existing_indexes = [index.name for index in self.pc.list_indexes()]
            
            if self.index_name not in existing_indexes:
                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric='cosine',
                    spec={
                        'serverless': {
                            'cloud': 'aws',
                            'region': 'us-east-1'
                        }
                    }
                )
                st.info(f"✅ Created new index: {self.index_name}")
            
            self.index = self.pc.Index(self.index_name)
            
        except Exception as e:
            logging.error(f"Error initializing Pinecone: {str(e)}")
            st.error(f"❌ Failed to initialize vector store: {str(e)}")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> bool:
        """Add documents to vector store with better error handling"""
        if not self.index:
            st.error("❌ Vector store not initialized")
            return False
        
        try:
            vectors = []
            for doc in documents:
                if 'id' not in doc or 'values' not in doc or 'metadata' not in doc:
                    logging.warning(f"Skipping invalid document: {doc}")
                    continue
                
                # Ensure metadata is properly formatted
                metadata = self._sanitize_metadata(doc['metadata'])
                
                vector = {
                    'id': doc['id'],
                    'values': doc['values'],
                    'metadata': metadata
                }
                vectors.append(vector)
            
            if vectors:
                # Batch upsert
                batch_size = 100
                for i in range(0, len(vectors), batch_size):
                    batch = vectors[i:i + batch_size]
                    self.index.upsert(vectors=batch)
                
                logging.info(f"Successfully added {len(vectors)} documents to vector store")
                return True
            else:
                st.warning("⚠️ No valid documents to add")
                return False
                
        except Exception as e:
            logging.error(f"Error adding documents to vector store: {str(e)}")
            st.error(f"❌ Failed to add documents: {str(e)}")
            return False
    
    def similarity_search(self, query_vector: List[float], k: int = 5, filter: Optional[Dict] = None) -> List[Dict]:
        """Search for similar documents"""
        if not self.index:
            return []
        
        try:
            # Perform search
            search_results = self.index.query(
                vector=query_vector,
                top_k=k,
                include_metadata=True,
                include_values=False,
                filter=filter
            )
            
            # Format results
            results = []
            for match in search_results.matches:
                result = {
                    'id': match.id,
                    'score': float(match.score),
                    'content': match.metadata.get('content', ''),
                    'source': match.metadata.get('source', ''),
                    'metadata': match.metadata
                }
                results.append(result)
            
            return results
            
        except Exception as e:
            logging.error(f"Error searching vector store: {str(e)}")
            return []
    
    def delete_document(self, document_id: str) -> bool:
        """Delete a document from vector store"""
        if not self.index:
            return False
        
        try:
            self.index.delete(ids=[document_id])
            logging.info(f"Deleted document: {document_id}")
            return True
        except Exception as e:
            logging.error(f"Error deleting document {document_id}: {str(e)}")
            return False
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        if not self.index:
            return {}
        
        try:
            stats = self.index.describe_index_stats()
            return {
                'total_vector_count': stats.total_vector_count,
                'dimension': stats.dimension,
                'index_fullness': stats.index_fullness,
                'namespaces': stats.namespaces
            }
        except Exception as e:
            logging.error(f"Error getting index stats: {str(e)}")
            return {}
    
    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize metadata for Pinecone storage"""
        sanitized = {}
        
        for key, value in metadata.items():
            # Pinecone metadata constraints
            if isinstance(value, (str, int, float, bool)):
                # Ensure string values are not too long
                if isinstance(value, str) and len(value) > 1000:
                    value = value[:1000] + "..."
                sanitized[key] = value
            elif isinstance(value, datetime):
                sanitized[key] = value.isoformat()
            elif isinstance(value, (list, tuple)):
                # Convert to string if it's a simple list
                sanitized[key] = str(value)[:1000]
            else:
                sanitized[key] = str(value)[:1000]
        
        return sanitized
    
    def backup_index(self, backup_path: str = "backup_vectors.json") -> bool:
        """Backup vector store data"""
        try:
            # This is a simplified backup - in production, you'd want more robust backup
            stats = self.get_index_stats()
            backup_data = {
                'timestamp': datetime.now().isoformat(),
                'stats': stats,
                'index_name': self.index_name
            }
            
            with open(backup_path, 'w') as f:
                json.dump(backup_data, f, indent=2)
            
            return True
        except Exception as e:
            logging.error(f"Error backing up index: {str(e)}")
            return False
    
    def clear_index(self) -> bool:
        """Clear all vectors from index (use with caution!)"""
        if not self.index:
            return False
        
        try:
            self.index.delete(delete_all=True)
            logging.info("Cleared all vectors from index")
            return True
        except Exception as e:
            logging.error(f"Error clearing index: {str(e)}")
            return False
