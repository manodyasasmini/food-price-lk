# Streamlit app image - works on AWS App Runner / ECS, Azure Container Apps / App Service, or any Docker host.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 STREAMLIT_SERVER_HEADLESS=true STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY foodprice/ foodprice/
COPY .streamlit/ .streamlit/
COPY streamlit_app.py .
COPY data/prices_clean.csv data/prices_clean.csv
COPY data/external/ data/external/
COPY models/ models/
COPY outputs/ outputs/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
