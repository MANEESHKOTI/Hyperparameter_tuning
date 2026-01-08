# Use an official Python runtime as a parent image 
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Set environment variables
# Prevents Python from writing pyc files to disc
ENV PYTHONDONTWRITEBYTECODE=1
# Prevents Python from buffering stdout and stderr
ENV PYTHONUNBUFFERED=1
# Set MLflow tracking URI to the mounted volume 
ENV MLFLOW_TRACKING_URI=file:///app/outputs/mlruns

# Install system dependencies (needed for some compiled libraries)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to leverage Docker cache 
COPY requirements.txt .

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Create the outputs directory 
RUN mkdir -p /app/outputs

# Copy the source code into the container
COPY src/ ./src/

# Run the optimization pipeline when the container launches 
# We use the module flag (-m) to ensure imports work correctly
CMD ["python", "-m", "src.optimize"]