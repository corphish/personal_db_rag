@echo off
echo =========================================
echo   Starting Persistent RAG Deployment
echo =========================================

set IMAGE_NAME=persistent-rag-image
set CONTAINER_NAME=persistent-rag-container

:: Define the port for your Windows machine
set HOST_PORT=9000
:: The internal port the Python app uses inside the container
set CONTAINER_PORT=8000

echo [1/3] Checking for existing containers...
docker stop %CONTAINER_NAME% >nul 2>&1
docker rm %CONTAINER_NAME% >nul 2>&1

echo [2/3] Building the Docker image...
docker build -t %IMAGE_NAME% .

:: Notice the port mapping here: %HOST_PORT%:%CONTAINER_PORT%
echo [3/3] Running the container on port %HOST_PORT% with persistent storage...
docker run -d --name %CONTAINER_NAME% -p %HOST_PORT%:%CONTAINER_PORT% -v "%cd%\chroma_data:/app/chroma_data" %IMAGE_NAME%

echo =========================================
echo   Deployment Complete!
echo   API is running at: http://localhost:%HOST_PORT%
echo   View API Docs at:  http://localhost:%HOST_PORT%/docs
echo =========================================
pause