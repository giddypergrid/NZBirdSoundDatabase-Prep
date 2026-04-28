"""Benchmark (NUM_WORKERS, TFLITE_THREADS) configs on ~80 real files."""
import os, sys, time, multiprocessing as mp
from pathlib import Path

# Override config BEFORE importing process_embeddings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Configs to test: (workers, threads_per_worker)
CONFIGS = [(2, 1), (4, 1), (6, 1), (4, 2)]
N_FILES = 80           # files per config (after warm-up)
WARMUP = 2             # ignore first N files (XNNPACK compile)


def run_one(workers, threads, items):
    # Patch process_embeddings config in fresh subprocess
    code = f"""
import os, sys, time
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
sys.path.insert(0, r'{Path(__file__).parent}')
import process_embeddings as pe
pe.TFLITE_THREADS = {threads}
items = {items!r}
t0 = time.time()
if {workers} == 1:
    pe.worker_init()
    ok = 0
    for i, it in enumerate(items):
        r = pe.worker_process(it)
        if i == {WARMUP}:
            t_bench = time.time()
        if r[0] == 'ok': ok += 1
else:
    import multiprocessing as mp
    with mp.Pool({workers}, initializer=pe.worker_init) as p:
        ok = 0
        t_bench = None
        for i, r in enumerate(p.imap_unordered(pe.worker_process, items, chunksize=2)):
            if i == {WARMUP}:
                t_bench = time.time()
            if r[0] == 'ok': ok += 1
elapsed = time.time() - t_bench
n = len(items) - {WARMUP}
print(f'RESULT workers={workers} threads={threads} ok={{ok}}/{{len(items)}} '
      f'bench_files={{n}} bench_time={{elapsed:.1f}}s rate={{n/elapsed:.2f}}/s')
"""
    import subprocess
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("RESULT"):
            print("  " + line)
            return
    print("  FAILED:")
    print(r.stdout[-500:])
    print(r.stderr[-500:])


def main():
    sys.path.insert(0, str(Path(__file__).parent))
    import process_embeddings as pe
    total_needed = N_FILES + WARMUP
    items = []
    for fn, ec in pe.load_csv(pe.CSV_PATH):
        if pe.find_audio(fn, ec):
            items.append((fn, ec))
            if len(items) >= total_needed:
                break
    print(f"Bench items: {len(items)} (warmup {WARMUP}, measured {len(items)-WARMUP})")
    print()

    for workers, threads in CONFIGS:
        print(f"Running workers={workers} threads={threads} ...")
        run_one(workers, threads, items)
        print()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
