@echo off
cd /d "%~dp0"
docker info >nul 2>&1 || docker desktop start
curl.exe -fsS http://127.0.0.1:11434/api/tags >nul 2>&1 || start "" /min "E:\Ollama\app\ollama app.exe"
docker compose up -d --wait --wait-timeout 240 || goto fail
start "" "http://127.0.0.1:8099/"
exit /b 0
:fail
echo Check Docker Desktop and docker compose logs.
pause
exit /b 1
