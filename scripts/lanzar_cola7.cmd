@echo off
rem Espera a que termine la cola6 y entonces ejecuta la cola7 (384 px, semilla 42). Temporales y caches en D:.
set TEMP=D:\mariposa\_cache\tmp
set TMP=D:\mariposa\_cache\tmp
set YOLO_CONFIG_DIR=D:\mariposa\_cache\yolo
set TORCH_HOME=D:\mariposa\_cache\torch
set PYTHONPYCACHEPREFIX=D:\mariposa\_cache\pycache
set PYTHONUNBUFFERED=1
cd /d D:\mariposa\_cache
"D:\mariposa\.venv\Scripts\python.exe" -I -u "D:\mariposa\ABLACION_YOLO\scripts\esperar_y_correr_cola7.py" >> "D:\mariposa\ABLACION_YOLO\logs\cola7.log" 2>> "D:\mariposa\ABLACION_YOLO\logs\cola7.err.log"
