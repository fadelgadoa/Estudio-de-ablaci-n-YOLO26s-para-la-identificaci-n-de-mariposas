import subprocess, sys, os, time
EY = r"D:\mariposa\ENTRENAMIENTO_YOLO"; exp = sys.argv[1]; intento = sys.argv[2] if len(sys.argv) > 2 else "1"
esp = sys.argv[3:] or ["Phoebis_sennae", "Hamadryas_februa", "Hamadryas_feronia", "Dione_vanillae", "Danaus_gilippus", "Pyrisitia_leuce"]
env = dict(os.environ, TEMP=r"D:\mariposa\_cache\tmp", TMP=r"D:\mariposa\_cache\tmp", YOLO_CONFIG_DIR=r"D:\mariposa\_cache\yolo", TORCH_HOME=r"D:\mariposa\_cache\torch", PYTHONPYCACHEPREFIX=r"D:\mariposa\_cache\pycache")
for e in esp:
    t = time.time(); print(f"=== {e} {exp} i{intento}", flush=True)
    r = subprocess.run([r"D:\mariposa\.venv\Scripts\python.exe", os.path.join(EY, e, "scripts", "entrenar.py"), exp, "--intento", intento], cwd=r"D:\mariposa\_cache", env=env)
    print(f"=== {e} fin rc={r.returncode} {time.time()-t:.0f}s", flush=True)
