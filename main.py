import os
import logging
import asyncio
from typing import List, Dict, Any
import requests
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import openai
from PyPDF2 import PdfReader
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="HackRx 6.0 RAG System",
    description="Document Q&A system using RAG (Retrieval-Augmented Generation)",
    version="1.0.0"
)

# Security
security = HTTPBearer()

# Global variables for models
embedding_model = None
openai_client = None

class HackRxRequest(BaseModel):
    documents: str
    questions: List[str]

class HackRxResponse(BaseModel):
    answers: List[str]

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Simple token verification - in production, implement proper JWT validation"""
    if credentials.credentials != "test-token":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials

@app.on_event("startup")
async def startup_event():
    """Initialize models and OpenAI client on startup"""
    global embedding_model, openai_client
    
    # Initialize OpenAI client
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    
    openai_client = openai.OpenAI(api_key=openai_api_key)
    
    # Initialize sentence transformer model
    logger.info("Loading embedding model...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    logger.info("Models loaded successfully!")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "HackRx RAG System is running"}

def download_pdf(url: str) -> str:
    """Download PDF from URL and return local path"""
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
        temp_file.write(response.content)
        temp_file.close()
        
        return temp_file.name
    except Exception as e:
        logger.error(f"Error downloading PDF: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Failed to download PDF: {str(e)}")

def extract_text_from_pdf(pdf_path: str) -> List[str]:
    """Extract text from PDF and split into chunks"""
    try:
        reader = PdfReader(pdf_path)
        chunks = []
        
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                # Split text into smaller chunks (roughly 500 characters each)
                words = text.split()
                chunk_size = 100  # words per chunk
                
                for i in range(0, len(words), chunk_size):
                    chunk = ' '.join(words[i:i + chunk_size])
                    if len(chunk.strip()) > 50:  # Only keep substantial chunks
                        chunks.append(f"Page {page_num + 1}: {chunk}")
        
        return chunks
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Failed to extract text from PDF: {str(e)}")

def create_vector_store(chunks: List[str]) -> tuple:
    """Create FAISS vector store from text chunks"""
    try:
        # Generate embeddings
        embeddings = embedding_model.encode(chunks)
        embeddings = np.array(embeddings).astype('float32')
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        index.add(embeddings)
        
        return index, chunks
    except Exception as e:
        logger.error(f"Error creating vector store: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to create vector store: {str(e)}")

def retrieve_relevant_chunks(query: str, index, chunks: List[str], k: int = 5) -> List[str]:
    """Retrieve most relevant chunks for a query"""
    try:
        # Generate query embedding
        query_embedding = embedding_model.encode([query])
        query_embedding = np.array(query_embedding).astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search for similar chunks
        scores, indices = index.search(query_embedding, k)
        
        # Return relevant chunks
        relevant_chunks = [chunks[idx] for idx in indices[0]]
        return relevant_chunks
    except Exception as e:
        logger.error(f"Error retrieving chunks: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve relevant chunks: {str(e)}")

def generate_answer(question: str, context_chunks: List[str]) -> str:
    """Generate answer using OpenAI with retrieved context"""
    try:
        # Combine context chunks
        context = "\n\n".join(context_chunks)
        
        # Create prompt
        prompt = f"""Based on the following context from the document, please answer the question. 
If the answer is not found in the context, say "I cannot find this information in the provided document."

Context:
{context}

Question: {question}

Answer:"""

        # Generate response using OpenAI
        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided document context. Be concise and accurate."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.1
        )
        
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Error generating answer: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {str(e)}")

@app.post("/hackrx/run", response_model=HackRxResponse)
async def hackrx_run(request: HackRxRequest, token: str = Depends(verify_token)):
    """Main endpoint for HackRx RAG system"""
    try:
        logger.info(f"Processing request with {len(request.questions)} questions")
        
        # Download and process PDF
        pdf_path = download_pdf(request.documents)
        
        try:
            # Extract text chunks
            chunks = extract_text_from_pdf(pdf_path)
            logger.info(f"Extracted {len(chunks)} chunks from PDF")
            
            if not chunks:
                raise HTTPException(status_code=400, detail="No text content found in PDF")
            
            # Create vector store
            index, chunk_list = create_vector_store(chunks)
            
            # Process each question
            answers = []
            for question in request.questions:
                logger.info(f"Processing question: {question}")
                
                # Retrieve relevant chunks
                relevant_chunks = retrieve_relevant_chunks(question, index, chunk_list, k=5)
                
                # Generate answer
                answer = generate_answer(question, relevant_chunks)
                answers.append(answer)
                
                logger.info(f"Generated answer: {answer[:100]}...")
            
            return HackRxResponse(answers=answers)
            
        finally:
            # Clean up temporary file
            try:
                os.unlink(pdf_path)
            except:
                pass
                
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "HackRx 6.0 RAG System",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "main": "/hackrx/run"
        }
    }

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
