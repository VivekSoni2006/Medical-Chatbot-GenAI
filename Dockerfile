FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Upgrade pip
RUN python -m pip install --upgrade pip --timeout 180 --retries 10

# Install CPU-only PyTorch
RUN pip install --no-cache-dir --timeout 180 --retries 10 \
    torch --index-url https://download.pytorch.org/whl/cpu

# Copy dependency and package configuration
COPY requirements.txt setup.py ./
COPY src/ ./src/

# Install project dependencies
RUN pip install --no-cache-dir --timeout 180 --retries 10 \
    -r requirements.txt

# Copy remaining project files
COPY . .

EXPOSE 8080

# Start Gunicorn server
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "4", "--timeout", "240", "app:app"]