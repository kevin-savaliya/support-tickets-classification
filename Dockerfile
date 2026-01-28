
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies if any (none strictly needed for basic python)

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and datasets
COPY src/ src/
COPY datasets/ datasets/

# Environment variables
ENV MLFLOW_TRACKING_URI=file:///app/mlruns
# We interpret that the docker container will run the API.
# The API needs the model. 
# Providing the model: 
# Option A: Mount the mlruns directory from host. (Simplest for this task)
# Option B: Bake the model into the image. (Better for real production)
# For this task, "Add Docker support for portable deployment", I will assume we mount the data or trained model.
# OR, the pipeline runs INSIDE docker? 
# "Only deploy/register... Add Docker support". 
# Usually means: Build a docker image THAT contains the model.
# But MLflow registry is local. 
# I will setup the Dockerfile to serve the API, and assume MLFLOW_TRACKING_URI is mounted or set.

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
