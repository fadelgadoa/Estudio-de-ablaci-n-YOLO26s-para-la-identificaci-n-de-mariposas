@echo off
rem Uso: lanzar_cola.cmd cola5   (lee D:\mariposa\ABLACION_YOLO\cola5.csv, log en logs\cola5.log)
rem Temporales y caches en D:. Salta lo hecho y reanuda lo interrumpido.
set N=%1
set TEMP=D:\mariposa\_cache\tmp
set TMP=D:\mariposa\_cache\tmp
set YOLO_CONFIG_DIR=D:\mariposa\_cache\yolo
set TORCH_HOME=D:\mariposa\_cache\torch
set PYTHONPYCACHEPREFIX=D:\mariposa\_cache\pycache
set PYTHONUNBUFFERED=1
cd /d D:\mariposa\_cache
"D:\mariposa\.venv\Scripts\python.exe" -I -u "D:\mariposa\ABLACION_YOLO\scripts\ablacion.py" cola "D:\mariposa\ABLACION_YOLO\%N%.csv" >> "D:\mariposa\ABLACION_YOLO\logs\%N%.log" 2>> "D:\mariposa\ABLACION_YOLO\logs\%N%.err.log"
