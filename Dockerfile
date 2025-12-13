# ============================
# 1) BASE IMAGE WITH CUDA + PYTHON
# ============================
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Avoid interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# ============================
# 2) INSTALL SYSTEM DEPENDENCIES
# ============================
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    wget \
    libffi-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Use python3 everywhere
RUN ln -s /usr/bin/python3 /usr/bin/python

# ============================
# 3) UPGRADE PIP
# ============================
RUN pip install --upgrade pip setuptools wheel

# ============================
# 4) INSTALL PYTORCH WITH CUDA 12.1
# ============================
RUN pip install torch==2.3.0+cu121 torchvision==0.18.0+cu121 torchaudio==2.3.0 \
    --index-url https://download.pytorch.org/whl/cu121

# ============================
# 5) INSTALL NLP PACKAGES
# ============================
RUN pip install \
    transformers==4.40.0 \
    spacy==3.7.4 \
    fastcoref==2.1.6 \
    nltk==3.8.1 \
    sentence-transformers==3.0.1 \
    pandas==2.2.2 \
    scikit-learn==1.4.2 \
    umap-learn==0.5.6 \
    matplotlib==3.8.4 \
    seaborn==0.13.2 \
    scipy==1.13.1

# SpaCy model
RUN pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

# ============================
# 6) COPY PROJECT FILES
# ============================
WORKDIR /app
COPY . /app

# ============================
# 7) RUN SCRIPT when container starts
# ============================
CMD ["python", "src/coref_extraction.py"]
