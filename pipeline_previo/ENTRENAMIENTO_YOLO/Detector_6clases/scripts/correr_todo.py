# Lanza E1, E2, E3 en serie; si hay last.pt de una corrida incompleta la reanuda; si ya hay metricas.json la salta. Logs en ../logs.
import subprocess, os, time
B = r"D:\mariposa\ENTRENAMIENTO_YOLO\Detector_6clases"; os.makedirs(os.path.join(B, "logs"), exist_ok=True)
env = dict(os.environ, TEMP=r"D:\mariposa\_cache\tmp", TMP=r"D:\mariposa\_cache\tmp", YOLO_CONFIG_DIR=r"D:\mariposa\_cache\yolo", TORCH_HOME=r"D:\mariposa\_cache\torch", PYTHONPYCACHEPREFIX=r"D:\mariposa\_cache\pycache")
for e in ("E1", "E2", "E3"):
    run = os.path.join(B, "resultados", e)
    if os.path.exists(os.path.join(run, "metricas.json")): continue
    args = ["--resume"] if os.path.exists(os.path.join(run, "weights", "last.pt")) else []
    t = time.time(); print("===", e, args, flush=True)
    with open(os.path.join(B, "logs", e + ".log"), "a") as lg:
        r = subprocess.run([r"D:\mariposa\.venv\Scripts\python.exe", "-I", os.path.join(B, "scripts", "entrenar.py"), e] + args, cwd=r"D:\mariposa\_cache", env=env, stdout=lg, stderr=subprocess.STDOUT)
    print("=== fin", e, "rc", r.returncode, f"{time.time()-t:.0f}s", flush=True)
    if r.returncode: break
