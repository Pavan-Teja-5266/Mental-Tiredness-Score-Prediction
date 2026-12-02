FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Needs model.pkl in project root BEFORE docker build
COPY app.py .
COPY model.pkl .
COPY src/ ./src/
COPY reports/ ./reports/
COPY data/raw/ ./data/raw/

EXPOSE 8501

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]