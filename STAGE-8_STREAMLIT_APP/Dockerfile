# Build from the PROJECT ROOT:  docker build -t scm-app -f STAGE-8_STREAMLIT_APP/Dockerfile .
FROM python:3.11-slim
WORKDIR /project
COPY models/ models/
COPY stage6_7_outputs/ stage6_7_outputs/
COPY STAGE-8_STREAMLIT_APP/ STAGE-8_STREAMLIT_APP/
RUN pip install --no-cache-dir -r STAGE-8_STREAMLIT_APP/requirements.txt
WORKDIR /project/STAGE-8_STREAMLIT_APP
EXPOSE 8501 8000
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
