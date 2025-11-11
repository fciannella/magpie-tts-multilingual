# Dockerfile.gradio
FROM python:3.12

WORKDIR /app

COPY requirements.txt .

RUN pip install -r requirements.txt

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    git \
    wget \
    curl \
    lsof \
    vim \
    && rm -rf /var/lib/apt/lists/*

COPY . .

# RUN pip install -e tme-tts-lcel/packages/tme-tts-apps
# RUN pip install -e tme-tts-lcel/packages/podcasts
# RUN pip install -e tme-tts-lcel/packages/chapters-bullets

RUN mkdir -p /app/audio_files /app/logs

# Make the start and stop scripts executable
RUN chmod +x /app/start_interfaces.sh /app/stop_interfaces.sh

# Expose ports for Gradio and FastAPI
EXPOSE 7861 8020

# Use environment variables from .env file
# ENV $(cat .env | xargs)

# Set the entrypoint to our start script
ENTRYPOINT ["/app/start_interfaces.sh"] 

# ENTRYPOINT ["sh", "-c", "while true; do sleep 3600; done"]
