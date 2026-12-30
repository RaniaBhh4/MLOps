FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir streamlit requests

COPY interface.py .

EXPOSE 8501

CMD ["streamlit", "run", "interface.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
