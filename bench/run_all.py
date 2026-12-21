#!/usr/bin/env python3
"""Unified test framework (proposal figure 1, "測試框架"): runs every version on every graph with
the same parameters, writes CSVs under results/, keeps raw logs and a manifest of machine,
parameters and commands.

  python3 bench/run_all.py                      # all data/*.bin, every version that is built
  python3 bench/run_all.py --graphs wiki-Talk cit-Patents --repeat 5
  python3 bench/run_all.py --fresh              # delete old CSVs first

Outputs: results/graph_stats.csv, cpu_serial.csv, cpu_omp.csv, gpu.csv, correctness.csv,
         logs/*.log, run_manifest.json
Python only orchestrates: all PageRank computation is done by the C++/CUDA programs.
"""
import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
RES = os.path.join(ROOT, "results")
LOGS = os.path.join(RES, "logs")
COMMANDS = []


def sh(cmd, log=None, env=None, check=True):
    """Run a command, record it in the manifest, optionally tee its output into logs/."""
    COMMANDS.append(" ".join(cmd))
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True, text=True)
    out = p.stdout + p.stderr
    if log:
        with open(os.path.join(LOGS, log), "w") as f:
            f.write("$ " + " ".join(cmd) + "\n" + out)
    if check and p.returncode != 0:
        print(out, file=sys.stderr)
        raise SystemExit(f"command failed ({p.returncode}): {' '.join(cmd)}")
    return out


def tool(name):
    path = os.path.join(BUILD, name)
    return path if os.path.exists(path) else None


def capture(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="*", help="graph names (data/<name>.bin); default: all")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--threads", default="1,2,4,8")
    ap.add_argument("--chunk", type=int, default=256, help="chunk size of the dynamic schedule")
    ap.add_argument("--thresholds", default="8,16,32,64")
    ap.add_argument("--block", type=int, default=256, help="CUDA block size")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="remove old CSVs before running")
    a = ap.parse_args()

    os.makedirs(LOGS, exist_ok=True)
    csvs = {k: os.path.join(RES, f"{k}.csv") for k in ["graph_stats", "cpu_serial", "cpu_omp", "gpu", "correctness"]}
    if a.fresh:
        for p in csvs.values():
            if os.path.exists(p):
                os.remove(p)

    data = os.path.join(ROOT, "data")
    names = a.graphs or sorted(f[:-4] for f in os.listdir(data) if f.endswith(".bin"))
    if not names:
        raise SystemExit("no graphs: put .bin files in data/ (scripts/prepare_datasets.sh)")
    env_omp = {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}
    gpu = tool("pr_gpu") if not a.skip_gpu else None
    if not a.skip_gpu and not gpu:
        print("note: build/pr_gpu not found -> GPU runs skipped")

    manifest = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(), "platform": platform.platform(),
        "args": vars(a), "graphs": names,
        "cpu": capture(["lscpu"]), "gpu": capture(["nvidia-smi", "-L"]),
        "compiler": capture(["g++", "--version"]).splitlines()[:1],
        "nvcc": capture(["nvcc", "--version"]).splitlines()[-1:] if shutil.which("nvcc") else None,
    }

    for name in names:
        binp = os.path.join("data", f"{name}.bin")
        if not os.path.exists(os.path.join(ROOT, binp)):
            print(f"skip {name}: {binp} missing")
            continue
        print(f"== {name} ==")
        sh([tool("graphstat"), binp, "--name", name, "--csv", csvs["graph_stats"]], f"{name}_stats.log")

        # FP64 serial reference with the same number of iterations (accuracy yardstick, not a performance entry)
        ref = os.path.join("results", "ref", f"{name}_fp64_{a.iters}.f64")
        os.makedirs(os.path.dirname(os.path.join(ROOT, ref)), exist_ok=True)
        if not os.path.exists(os.path.join(ROOT, ref)):
            sh([tool("pr_serial"), binp, "--precision", "fp64", "--iters", str(a.iters), "--repeat", "1",
                "--warmup", "0", "--dump", ref], f"{name}_ref_fp64.log")

        def correctness(version, dump):
            out = sh([tool("rankcmp"), dump, ref])
            m = dict(re.findall(r"(\w+)=([-+0-9.eE]+)", out))
            new = not os.path.exists(csvs["correctness"])
            with open(csvs["correctness"], "a") as f:
                if new:
                    f.write("graph,version,l1,max_abs,top100_overlap\n")
                f.write(f"{name},{version},{m.get('l1')},{m.get('max_abs')},{m.get('top100_overlap')}\n")

        if not a.skip_cpu:
            sh([tool("pr_serial"), binp, "--name", name, "--precision", "fp32", "--iters", str(a.iters),
                "--repeat", str(a.repeat), "--warmup", "1", "--csv", csvs["cpu_serial"],
                "--dump", "results/ref/tmp_serial.f64"], f"{name}_serial.log")
            correctness("serial_fp32", os.path.join(ROOT, "results/ref/tmp_serial.f64"))
            for sched, chunk in (("static", 0), ("dynamic", a.chunk)):
                sh([tool("pr_omp"), binp, "--name", name, "--threads", a.threads, "--schedule", sched,
                    "--chunk", str(chunk), "--precision", "fp32", "--iters", str(a.iters), "--repeat", str(a.repeat),
                    "--warmup", "1", "--csv", csvs["cpu_omp"], "--dump", "results/ref/tmp_omp.f64"],
                   f"{name}_omp_{sched}.log", env=env_omp)
                correctness(f"omp_{sched}_{a.threads.split(',')[-1]}t", os.path.join(ROOT, "results/ref/tmp_omp.f64"))

        if gpu:
            for ver in ("thread", "warp", "hybrid"):
                cmd = [gpu, binp, "--name", name, "--version", ver, "--block", str(a.block), "--iters", str(a.iters),
                       "--repeat", str(a.repeat), "--warmup", "1", "--device", str(a.device), "--csv", csvs["gpu"],
                       "--dump", "results/ref/tmp_gpu.f64"]
                if ver == "hybrid":
                    cmd += ["--thresholds", a.thresholds]
                sh(cmd, f"{name}_gpu_{ver}.log")
                correctness(f"gpu_{ver}", os.path.join(ROOT, "results/ref/tmp_gpu.f64"))

    with open(os.path.join(RES, "run_manifest.json"), "w") as f:
        manifest["commands"] = COMMANDS
        json.dump(manifest, f, indent=1)
    print("done. next: python3 bench/collect.py && python3 bench/plot.py")


if __name__ == "__main__":
    main()
