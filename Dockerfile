# Real-Time E-Commerce Customer Churn & Sentiment Engine — Dashboard container
FROM python:3.11-slim

WORKDIR /app

# System deps: none beyond what's needed to build wheels for sklearn/xgboost/scipy
RUN DEBIAN_FRONTEND=noninteractive apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (separate layer -> cached unless requirements change)
COPY requirements-dashboard.txt .
RUN pip install --no-cache-dir -r requirements-dashboard.txt

# Copy only what the dashboard actually needs at runtime:
# - dashboard/app.py
# - models/*.pkl and *.png (trained artifacts + diagnostic plots)
# - data/processed/churn_final_scored.csv (portfolio tab)
COPY dashboard/ ./dashboard/
COPY models/ ./models/
COPY data/processed/churn_final_scored.csv ./data/processed/churn_final_scored.csv

EXPOSE 8501

# Streamlit's built-in health endpoint
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "dashboard/app.py", \
            "--server.port=8501", \
            "--server.address=0.0.0.0", \
            "--server.headless=true"]