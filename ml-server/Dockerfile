# Comment Guard ML service. Works on x86-64 and on ARM64 (Oracle Ampere A1).
FROM python:3.13-slim

# libraries needed by OpenCV (used by EasyOCR)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 HF_HOME=/home/user/hf-cache
WORKDIR /home/user/app

# PyTorch CPU build (same version as Colab). The CPU index has both x86-64 and ARM64 (aarch64) wheels,
# and avoids the large CUDA libraries that the normal PyPI ARM64 build pulls in.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# download the public helper models once, while building (faster start)
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"
RUN python -c "from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification as M; \
[(AutoTokenizer.from_pretrained(n), M.from_pretrained(n)) for n in ['cardiffnlp/twitter-roberta-base-sentiment-latest', 'cardiffnlp/twitter-roberta-base-emotion-multilabel-latest']]; \
AutoConfig.from_pretrained('bert-base-uncased')"

COPY --chown=user app.py notebook_code.py ./
EXPOSE 7860
CMD ["python", "app.py"]
