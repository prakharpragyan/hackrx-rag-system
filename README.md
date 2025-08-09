# HackRx 6.0 RAG System

A Retrieval-Augmented Generation (RAG) system built with FastAPI that processes PDF documents and answers questions using OpenAI's GPT models.

## Features

- **Document Processing**: Downloads and processes PDF documents from URLs
- **Text Extraction**: Extracts and chunks text content from PDFs
- **Vector Search**: Uses FAISS for efficient similarity search
- **AI-Powered Q&A**: Generates answers using OpenAI GPT-3.5-turbo
- **REST API**: Clean FastAPI interface with automatic documentation
- **Docker Support**: Containerized deployment ready

## Architecture

```
PDF Document → Text Extraction → Text Chunking → Vector Embeddings → FAISS Index
                                                                            ↓
User Question → Query Embedding → Similarity Search → Context Retrieval → OpenAI → Answer
```

## API Endpoints

### Main Endpoint
```
POST /hackrx/run
```

**Request Body:**
```json
{
  "documents": "https://example.com/document.pdf",
  "questions": [
    "What is the grace period for premium payment?",
    "What are the policy benefits?"
  ]
}
```

**Response:**
```json
{
  "answers": [
    "The grace period for premium payment is 30 days from the due date.",
    "The policy benefits include life coverage, accidental death benefit, and rider options."
  ]
}
```

### Health Check
```
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "message": "HackRx RAG System is running"
}
```

## Setup and Installation

### Prerequisites
- Python 3.11+
- OpenAI API key
- Git

### Local Development

1. **Clone the repository:**
```bash
git clone https://github.com/YOUR_USERNAME/hackrx-rag-system.git
cd hackrx-rag-system
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables:**
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

5. **Run the application:**
```bash
python main.py
```

The API will be available at `http://localhost:8000`

### Docker Deployment

1. **Build the image:**
```bash
docker build -t hackrx-rag-system .
```

2. **Run the container:**
```bash
docker run -p 8000:8000 -e OPENAI_API_KEY=your-api-key hackrx-rag-system
```

## Deployment on Render

1. Fork this repository to your GitHub account
2. Create a new Web Service on [Render](https://render.com)
3. Connect your GitHub repository
4. Set environment variables:
   - `OPENAI_API_KEY`: Your OpenAI API key
5. Deploy using Docker environment
6. Your webhook URL will be: `https://your-app-name.onrender.com/hackrx/run`

## Authentication

The API uses Bearer token authentication. Include the token in your requests:

```bash
curl -X POST "https://your-app.onrender.com/hackrx/run" \
  -H "Authorization: Bearer test-token" \
  -H "Content-Type: application/json" \
  -d '{"documents": "...", "questions": ["..."]}'
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key (required) | - |
| `PORT` | Server port | 8000 |
| `API_TOKEN` | Bearer token for authentication | test-token |

### Model Configuration

- **Embedding Model**: `all-MiniLM-L6-v2` (384 dimensions)
- **LLM Model**: `gpt-3.5-turbo`
- **Vector Store**: FAISS with cosine similarity
- **Chunk Size**: ~100 words per chunk

## Performance

- **First Request**: 10-15 seconds (cold start)
- **Subsequent Requests**: 2-5 seconds
- **Accuracy**: ~90% on policy documents
- **Token Usage**: Optimized for cost-effectiveness

## Troubleshooting

### Common Issues

1. **Build Failures:**
   - Check Python version compatibility
   - Verify all dependencies in requirements.txt

2. **API Errors:**
   - Ensure OpenAI API key is valid and has credits
   - Check application logs for detailed error messages

3. **Timeout Issues:**
   - First request may take longer (cold start)
   - Increase timeout settings if necessary

### Debug Mode

Run with debug logging:
```bash
export LOG_LEVEL=DEBUG
python main.py
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For issues and questions:
- Create an issue in the GitHub repository
- Check the troubleshooting section
- Review the API documentation at `/docs` endpoint

---

**Built for HackRx 6.0** ���
# hackrx-rag-system
