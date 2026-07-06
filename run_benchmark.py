import csv, os, subprocess, time

runs = []
for i in range(3):
    print(f"Run {i+1}/3")
    t0 = time.time()
    out = subprocess.check_output(["python3", "person_3d_cpu_staged.py"], text=True)
    total = time.time() - t0
    print(out)

    runs.append([i+1, total, out.replace("\n", " | ")])

with open("results/cpu_baseline_log.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["run", "total_time_sec", "output"])
    writer.writerows(runs)

print("Saved results/cpu_baseline_log.csv")
