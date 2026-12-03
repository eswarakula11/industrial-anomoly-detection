@echo off
title Industrial AI - Starting...
color 0A

echo ============================================
echo   Industrial AI - Starting Application
echo ============================================
echo.

:: Kill anything on port 8000 or 5173
echo Freeing ports...
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr ":8000 " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr ":5173 " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1
timeout /t 2 /nobreak >nul

echo Starting Backend (port 8000)...
start "Backend - Industrial AI" /min cmd /k "cd /d "C:\Users\Somesh Akula\OneDrive\Desktop\CAPSTONE1\backend" && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

echo Waiting for backend to start...
timeout /t 8 /nobreak >nul

echo Starting Frontend (port 5173)...
start "Frontend - Industrial AI" /min cmd /k "cd /d "C:\Users\Somesh Akula\OneDrive\Desktop\CAPSTONE1\frontend" && npm run dev"

echo Waiting for frontend to start...
timeout /t 10 /nobreak >nul

echo Opening browser...
start "" "http://localhost:5173"

echo.
echo ============================================
echo   App is running!
echo   Frontend : http://localhost:5173
echo   Backend  : http://127.0.0.1:8000
echo   API Docs : http://127.0.0.1:8000/docs
echo ============================================
echo.
echo Keep this window open. Close it to stop everything.
echo.
pause
