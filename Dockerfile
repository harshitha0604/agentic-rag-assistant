FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only PyTorch keeps the image much smaller than the default CUDA build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501
# Build the vector index on start-up, then launch the chat UI.
CMD ["sh", "-c", "python -m rag_assistant.ingest --reset && streamlit run app.py --server.address=0.0.0.0 --server.port=8501"]
