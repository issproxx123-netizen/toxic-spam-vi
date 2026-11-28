import itertools, random, subprocess, sys

task, model = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12         # số tổ hợp thử
grid = {
    "--emb": [64, 128, 256],
    "--hid": [64, 128],
    "--drop": [0.3, 0.5],
    "--lr": [1e-3, 3e-4],
    "--w1": [1, 3] if task == "toxic" else [1],
}
combos = list(itertools.product(*grid.values()))
random.seed(0)
random.shuffle(combos)
for i, c in enumerate(combos[:n], 1):
    args = [sys.executable, "src/train_scratch.py", task, model, "--seed", "1"]
    for k, v in zip(grid.keys(), c):
        args += [k, str(v)]
    print(f"[{i}/{min(n, len(combos))}]", " ".join(args[5:]))
    subprocess.run(args)