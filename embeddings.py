"""
Enhanced Embedding Manager for Spanda Help Bot with robust error handling
Fixed common embedding creation failures
"""

from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
import numpy as np
import logging
import streamlit as st
import hashlib
import json
import os
from datetime import datetime
import time

class EmbeddingManager:
    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = None
        self.cache = {}
        self.cache_file = "embedding_cache.json"
        self.model_loaded = False
        self.load_model()
        self.load_cache()
    
    def load_model(self):
        """Load the sentence transformer model with comprehensive error handling"""
        try:
            # Show loading message
            with st.spinner(f"Loading embedding model: {self.model_name}"):
                self.model = SentenceTransformer(self.model_name)
                self.model_loaded = True
                
            st.success(f"✅ Embedding model loaded successfully!")
            logging.info(f"Loaded embedding model: {self.model_name}")
            return True
            
        except Exception as e:
            error_msg = str(e)
            st.error(f"❌ Failed to load embedding model: {error_msg}")
            logging.error(f"Error loading embedding model: {error_msg}")
            
            # Try fallback models
            fallback_models = [
                'sentence-transformers/all-MiniLM-L6-v2',
                'sentence-transformers/all-mpnet-base-v2',
                'sentence-transformers/paraphrase-MiniLM-L6-v2'
            ]
            
            for fallback_model in fallback_models:
                if fallback_model != self.model_name:
                    try:
                        st.info(f"Trying fallback model: {fallback_model}")
                        self.model = SentenceTransformer(fallback_model)
                        self.model_name = fallback_model
                        self.model_loaded = True
                        st.success(f"✅ Loaded fallback model: {fallback_model}")
                        return True
                    except Exception as fallback_error:
                        continue
            
            self.model_loaded = False
            return False
    
    def load_cache(self):
        """Load embedding cache from file"""
        try:
            if os.path.exists(self.cache_file):
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    self.cache = json.load(f)
                logging.info(f"Loaded {len(self.cache)} cached embeddings")
        except Exception as e:
            logging.warning(f"Could not load embedding cache: {str(e)}")
            self.cache = {}
    
    def save_cache(self):
        """Save embedding cache to file"""
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, ensure_ascii=False)
        except Exception as e:
            logging.warning(f"Could not save embedding cache: {str(e)}")
    
    def _get_text_hash(self, text: str) -> str:
        """Generate hash for text to use as cache key"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _validate_text(self, text: str) -> tuple[bool, str]:
        """Validate text before creating embedding"""
        if not text or not isinstance(text, str):
            return False, "Text is empty or not a string"
        
        text = text.strip()
        if len(text) < 1:
            return False, "Text is empty after stripping whitespace"
        
        if len(text) > 8000:  # Most models have token limits
            return False, f"Text too long ({len(text)} chars). Maximum is 8000 characters."
        
        # Check for non-printable characters that might cause issues
        if not any(c.isprintable() and not c.isspace() for c in text):
            return False, "Text contains no printable characters"
        
        return True, "Text is valid"
    
    def create_embedding(self, text: str) -> Optional[List[float]]:
        """Create embedding for single text with comprehensive error handling"""
        if not self.model_loaded:
            if not self.load_model():
                raise Exception("Embedding model not available")
        
        # Validate input text
        is_valid, error_msg = self._validate_text(text)
        if not is_valid:
            raise Exception(f"Text validation failed: {error_msg}")
        
        text = text.strip()
        
        # Check cache first
        text_hash = self._get_text_hash(text)
        if text_hash in self.cache:
            return self.cache[text_hash]
        
        try:
            # Create embedding with retries
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    # Ensure model is still loaded
                    if not hasattr(self.model, 'encode'):
                        raise Exception("Model encode method not available")
                    
                    # Create embedding
                    embedding = self.model.encode([text], 
                                                convert_to_numpy=True, 
                                                normalize_embeddings=True,
                                                show_progress_bar=False)
                    
                    if embedding is None or len(embedding) == 0:
                        raise Exception("Model returned empty embedding")
                    
                    embedding_vector = embedding[0]
                    
                    # Validate embedding
                    if not isinstance(embedding_vector, np.ndarray):
                        raise Exception("Invalid embedding format returned by model")
                    
                    if len(embedding_vector) == 0:
                        raise Exception("Empty embedding vector")
                    
                    # Check for NaN or infinite values
                    if np.any(np.isnan(embedding_vector)) or np.any(np.isinf(embedding_vector)):
                        raise Exception("Embedding contains NaN or infinite values")
                    
                    embedding_list = embedding_vector.tolist()
                    
                    # Cache the result
                    self.cache[text_hash] = embedding_list
                    
                    return embedding_list
                    
                except Exception as retry_error:
                    if attempt < max_retries - 1:
                        time.sleep(1)  # Wait before retry
                        continue
                    else:
                        raise retry_error
            
        except Exception as e:
            error_details = str(e)
            logging.error(f"Error creating embedding for text (length: {len(text)}): {error_details}")
            raise Exception(f"Embedding creation failed: {error_details}")
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings for multiple texts with batch processing and error handling"""
        if not self.model_loaded:
            if not self.load_model():
                raise Exception("Embedding model not available")
        
        if not texts or len(texts) == 0:
            return []
        
        embeddings = []
        failed_indices = []
        
        # Validate all texts first
        validated_texts = []
        for i, text in enumerate(texts):
            is_valid, error_msg = self._validate_text(text)
            if is_valid:
                validated_texts.append((i, text.strip()))
            else:
                failed_indices.append(i)
                logging.warning(f"Skipping text {i}: {error_msg}")
        
        if not validated_texts:
            raise Exception("No valid texts found for embedding creation")
        
        # Process validated texts
        try:
            # Check cache for each text
            uncached_texts = []
            uncached_indices = []
            
            for i, (original_index, text) in enumerate(validated_texts):
                text_hash = self._get_text_hash(text)
                if text_hash in self.cache:
                    embeddings.append((original_index, self.cache[text_hash]))
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(original_index)
            
            # Process uncached texts in smaller batches to avoid memory issues
            if uncached_texts:
                batch_size = min(32, len(uncached_texts))  # Process in smaller batches
                
                for i in range(0, len(uncached_texts), batch_size):
                    batch_texts = uncached_texts[i:i + batch_size]
                    batch_indices = uncached_indices[i:i + batch_size]
                    
                    try:
                        batch_embeddings = self.model.encode(batch_texts,
                                                           convert_to_numpy=True,
                                                           normalize_embeddings=True,
                                                           show_progress_bar=False,
                                                           batch_size=batch_size)
                        
                        for j, embedding in enumerate(batch_embeddings):
                            if embedding is not None and len(embedding) > 0:
                                embedding_list = embedding.tolist()
                                embeddings.append((batch_indices[j], embedding_list))
                                
                                # Cache the result
                                text_hash = self._get_text_hash(batch_texts[j])
                                self.cache[text_hash] = embedding_list
                            else:
                                failed_indices.append(batch_indices[j])
                    
                    except Exception as batch_error:
                        # Fallback to individual processing for this batch
                        for j, text in enumerate(batch_texts):
                            try:
                                embedding = self.create_embedding(text)
                                embeddings.append((batch_indices[j], embedding))
                            except Exception:
                                failed_indices.append(batch_indices[j])
            
            # Sort embeddings by original index and extract just the embeddings
            embeddings.sort(key=lambda x: x[0])
            result_embeddings = [emb for _, emb in embeddings]
            
            # Save cache periodically
            if len(self.cache) % 50 == 0:
                self.save_cache()
            
            if failed_indices:
                logging.warning(f"Failed to create embeddings for {len(failed_indices)} texts")
            
            return result_embeddings
            
        except Exception as e:
            error_msg = f"Batch embedding creation failed: {str(e)}"
            logging.error(error_msg)
            raise Exception(error_msg)
    
    def similarity_score(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        try:
            if not embedding1 or not embedding2:
                return 0.0
            
            # Convert to numpy arrays
            vec1 = np.array(embedding1, dtype=np.float32)
            vec2 = np.array(embedding2, dtype=np.float32)
            
            # Check for valid dimensions
            if len(vec1) != len(vec2):
                return 0.0
            
            # Calculate cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            
            # Ensure result is valid
            if np.isnan(similarity) or np.isinf(similarity):
                return 0.0
            
            return float(similarity)
            
        except Exception as e:
            logging.error(f"Error calculating similarity: {str(e)}")
            return 0.0
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the embedding model"""
        if not self.model_loaded or not self.model:
            return {"status": "Model not loaded"}
        
        try:
            return {
                'model_name': self.model_name,
                'model_loaded': self.model_loaded,
                'max_seq_length': getattr(self.model, 'max_seq_length', 512),
                'dimension': self.model.get_sentence_embedding_dimension(),
                'cache_size': len(self.cache),
                'device': str(getattr(self.model, 'device', 'cpu'))
            }
        except Exception as e:
            return {"status": f"Error getting model info: {str(e)}"}
    
    def clear_cache(self):
        """Clear the embedding cache"""
        self.cache = {}
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)
        logging.info("Cleared embedding cache")

def prepare_document_for_storage(
    content: str, 
    source: str, 
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Prepare document for vector storage with robust error handling"""
    
    try:
        # Validate inputs
        if not content or not isinstance(content, str):
            raise Exception("Content is empty or not a string")
        
        content = content.strip()
        if len(content) < 10:
            raise Exception("Content too short (less than 10 characters)")
        
        # Generate unique ID
        doc_id = f"doc_{hashlib.md5(f'{content}{source}'.encode('utf-8')).hexdigest()[:12]}"
        
        # Prepare metadata
        doc_metadata = {
            'content': content[:500],  # Store first 500 chars in metadata
            'source': source or 'unknown',
            'timestamp': datetime.now().isoformat(),
            'content_length': len(content)
        }
        
        if metadata:
            # Sanitize metadata
            for key, value in metadata.items():
                if isinstance(value, (str, int, float, bool)):
                    doc_metadata[key] = value
                else:
                    doc_metadata[key] = str(value)
        
        # Create embedding with error handling
        try:
            embedding_manager = EmbeddingManager()
            embedding = embedding_manager.create_embedding(content)
            
            if not embedding:
                raise Exception("Embedding creation returned None")
            
            return {
                'id': doc_id,
                'values': embedding,
                'metadata': doc_metadata
            }
            
        except Exception as embedding_error:
            raise Exception(f"Failed to create embedding: {str(embedding_error)}")
    
    except Exception as e:
        raise Exception(f"Document preparation failed: {str(e)}")
