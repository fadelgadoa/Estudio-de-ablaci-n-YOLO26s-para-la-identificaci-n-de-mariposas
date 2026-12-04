@echo off
rem Lanza la cola4 con temporales y caches en D:. Reanuda sola lo interrumpido.
set TEMP=D:\mariposa\_cache\tmp
set TMP=D:\mariposa\_cache\tmp
set YOLO_CONFIG_DIR=D:\mariposa\_cache\yolo
set TORCH_HOME=D:\mariposa\_cache\torch
set PYTHONPYCACHEPREFIX=D:\mariposa\_cache\pycache
set PYTHONUNBUFFERED=1
cd /d D:\mariposa\_cache
"D:\mariposa\.venv\Scripts\python.exe" -I -u "D:\mariposa\ABLACION_YOLO\scripts\ablacion.py" cola "D:\mariposa\ABLACION_YOLO\cola4.csv" >> "D:\mariposa\ABLACION_YOLO\logs\cola4.log" 2>> "D:\mariposa\ABLACION_YOLO\logs\cola4.err.log"
