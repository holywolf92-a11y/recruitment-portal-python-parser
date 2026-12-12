# Using python 3.9 which often has better pre-built wheel support for dlib
FROM python:3.9-bookworm

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive

# LibreOffice turns Word CVs into PDFs (word_to_pdf.py). The fonts stand in for Calibri, Cambria,
# Arial and Times, and cover Urdu and Arabic. The base image has to stay on a Debian release that
# still gets updates: on bullseye, apt-get failed because its packages had been moved away.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libreoffice-writer-nogui \
        fonts-crosextra-carlito fonts-crosextra-caladea fonts-liberation fonts-dejavu-core fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Upgrade pip
RUN pip install --upgrade pip

# Copy and install requirements
COPY requirements.txt .

# Install dependencies
# Using --no-cache-dir to minimize image size
# Installing dlib explicitly first can help debug if it fails
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Fail the build (instead of the running service) if the app can't import/start.
# Dummy secrets are inline so they never persist in the image.
RUN PYTHON_HMAC_SECRET=build-smoke OPENAI_API_KEY=build-smoke python -c "import main; from fastapi.testclient import TestClient; r = TestClient(main.app).get('/health'); assert r.status_code == 200, r.text; print('BUILD SMOKE OK')" \
    && python -m unittest tests.test_word_to_pdf tests.test_unreadable_cv tests.test_cv_not_id_paper tests.test_document_labels tests.test_claude_backup \
    && pip check

# Expose the port
EXPOSE 8000

# Command to run the application (exec so uvicorn receives SIGTERM)
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
