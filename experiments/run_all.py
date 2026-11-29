"""Ejecuta todos los experimentos en orden y regenera figuras/tablas."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for script in ("run_baselines.py", "run_sensitivity.py", "run_vi_analysis.py", "run_priority.py", "make_figures.py"):
    print(f"\n===== {script} =====", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True)
