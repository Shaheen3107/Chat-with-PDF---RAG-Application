FROM python:3.11-slim

WORKDIR /app

# Install packages first so Docker can reuse this step when only your code changes
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Download the embedding model now, so the service starts fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY rag_core.py loaders.py agent.py api.py ./

# Your documents are NOT inside the image: they are mounted when you run it.
# The Groq key is NOT inside the image either: it is passed when you run it.
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
