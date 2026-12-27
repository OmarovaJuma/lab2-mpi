import subprocess
import numpy as np
import os
import csv
import json
import re
import time


def run_mpi(script, processes, timeout=300):
    cmd = [
        "mpirun", "--oversubscribe", "-np", str(processes),
        "python3", script
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    try:
        result = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        print("WARNING: таймаут {} сек".format(timeout))
        return None

    output = result.stdout + result.stderr
    match = re.search(r"Время выполнения:\s*([\d.]+)\s*сек", output)
    if match:
        return float(match.group(1))
    else:
        print("WARNING: не удалось найти время в выводе")
        print(output[:500])
        return None


def main():
    print("Запуск замеров производительности для ЛР2...")

    M_dot = 50_000_000
    M_mat = 4000
    N_mat = 2000
    processes_list = [2, 4]
    num_runs = 5

    results = {
        "part1_dot": {"sequential": None, "parallel": {}},
        "part2_transpose": {"sequential": None, "parallel": {}}
    }

    # Часть 1
    print("\nЧасть 1: Скалярное произведение (M={})".format(M_dot))

    times_seq = []
    for _ in range(num_runs):
        a = np.arange(1, M_dot + 1, dtype=np.float64)
        start = time.perf_counter()
        result = np.dot(a, a)
        end = time.perf_counter()
        times_seq.append(end - start)
    t_seq_dot = float(np.median(times_seq))
    results["part1_dot"]["sequential"] = t_seq_dot
    print("Последовательная: {:.6f} сек".format(t_seq_dot))

    for p in processes_list:
        times_par = []
        for _ in range(num_runs):
            t = run_mpi("src/part1_dot_product.py", p)
            if t is not None:
                times_par.append(t)
        if times_par:
            t_par = float(np.median(times_par))
            speedup = t_seq_dot / t_par if t_par > 0 else 0
            results["part1_dot"]["parallel"][p] = {
                "time": t_par, "speedup": speedup
            }
            print("  {} процессов: {:.6f} сек, ускорение: {:.2f}".format(
                p, t_par, speedup))

    # Часть 2
    print("\nЧасть 2: Умножение A^T @ x (M={}, N={})".format(M_mat, N_mat))

    times_seq = []
    for _ in range(num_runs):
        np.random.seed(42)
        A = np.random.rand(M_mat, N_mat)
        x = np.random.rand(M_mat)
        start = time.perf_counter()
        result = np.dot(A.T, x)
        end = time.perf_counter()
        times_seq.append(end - start)
    t_seq_mat = float(np.median(times_seq))
    results["part2_transpose"]["sequential"] = t_seq_mat
    print("Последовательная: {:.6f} сек".format(t_seq_mat))

    for p in processes_list:
        times_par = []
        for _ in range(num_runs):
            t = run_mpi("src/part2_transpose_matvec.py", p)
            if t is not None:
                times_par.append(t)
        if times_par:
            t_par = float(np.median(times_par))
            speedup = t_seq_mat / t_par if t_par > 0 else 0
            results["part2_transpose"]["parallel"][p] = {
                "time": t_par, "speedup": speedup
            }
            print("  {} процессов: {:.6f} сек, ускорение: {:.2f}".format(
                p, t_par, speedup))

    os.makedirs("report", exist_ok=True)

    with open("report/performance.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Часть", "Процессы", "Время, сек", "Ускорение"])
        for p in processes_list:
            if p in results["part1_dot"]["parallel"]:
                d = results["part1_dot"]["parallel"][p]
                writer.writerow([
                    "Скалярное произведение", p,
                    "{:.6f}".format(d["time"]),
                    "{:.2f}".format(d["speedup"])
                ])
            if p in results["part2_transpose"]["parallel"]:
                d = results["part2_transpose"]["parallel"][p]
                writer.writerow([
                    "A^T @ x", p,
                    "{:.6f}".format(d["time"]),
                    "{:.2f}".format(d["speedup"])
                ])

    with open("report/raw_timings.json", "w") as f:
        json.dump(results, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        ax1 = axes[0]
        keys1 = sorted(results["part1_dot"]["parallel"].keys())
        ax1.plot([1] + keys1,
                 [results["part1_dot"]["sequential"]] +
                 [results["part1_dot"]["parallel"][p]["time"] for p in keys1],
                 "b-o", label="Время, сек")
        ax1.set_xlabel("Число процессов")
        ax1.set_ylabel("Время, сек")
        ax1.set_title("Часть 1: Скалярное произведение")
        ax1.grid(True)
        ax1.legend()

        ax2 = axes[1]
        keys2 = sorted(results["part2_transpose"]["parallel"].keys())
        ax2.plot([1] + keys2,
                 [results["part2_transpose"]["sequential"]] +
                 [results["part2_transpose"]["parallel"][p]["time"] for p in keys2],
                 "r-o", label="Время, сек")
        ax2.set_xlabel("Число процессов")
        ax2.set_ylabel("Время, сек")
        ax2.set_title("Часть 2: Умножение A^T @ x")
        ax2.grid(True)
        ax2.legend()

        plt.tight_layout()
        plt.savefig("report/speedup.png", dpi=150)
        print("\nГрафик сохранён в report/speedup.png")
    except ImportError:
        print("\nWARNING: matplotlib не установлен")

    print("\nРезультаты сохранены в report/performance.csv и report/raw_timings.json")


if __name__ == "__main__":
    main()