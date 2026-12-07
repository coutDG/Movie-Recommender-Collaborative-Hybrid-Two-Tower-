FROM python:3.11-slim
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
COPY backend/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
# Pin the query encoder to the same MiniLM family as the saved overview vectors.
ARG MODEL_BASE=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/855bcf54d21334332f75db10bdd48970ff0ef547
RUN mkdir -p artifacts/semantic_encoder && python -c "import sys, urllib.request; base=sys.argv[1]; urllib.request.urlretrieve(base+'/tokenizer.json', 'artifacts/semantic_encoder/tokenizer.json'); urllib.request.urlretrieve(base+'/onnx/model_quint8_avx2.onnx', 'artifacts/semantic_encoder/model.onnx')" "$MODEL_BASE"
COPY backend/ backend/
COPY artifacts/serving_32m/ artifacts/serving_32m/
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]

