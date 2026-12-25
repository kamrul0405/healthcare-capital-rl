"""Independent random control for the InvertedPendulum benchmark."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT/"configs/extension.json").read_text())["random_control"]
OUT = ROOT/"results/random_control"


def run():
    import gymnasium as gym
    env = gym.make("InvertedPendulum-v4")
    rows = []
    try:
        for s in SPEC["seeds"]:
            rng = np.random.default_rng(s)
            for e in range(SPEC["episodes"]):
                reset = SPEC["initial_reset"] + (s - SPEC["seeds"][0])*SPEC["episodes"] + e
                env.reset(seed=reset)
                total, length = 0., 0
                while True:
                    action = rng.uniform(env.action_space.low, env.action_space.high).astype(env.action_space.dtype)
                    _, reward, terminal, truncated, _ = env.step(action)
                    total += reward
                    length += 1
                    if terminal or truncated:
                        break
                rows.append([s, reset, length, total])
    finally:
        env.close()
    return rows


def write(path, header, rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def summarize(rows, dest):
    data=np.array(rows,float)
    expected = len(SPEC["seeds"])*SPEC["episodes"]
    if data.shape != (expected,4) or not np.isfinite(data).all() or len(np.unique(data[:,1]))!=expected:
        raise ValueError("Invalid random control records")
    results=[]
    for s in SPEC["seeds"]:
        part=data[data[:,0]==s]
        if len(part)!=SPEC["episodes"]:
            raise ValueError("Missing episodes")
        results.append([s,len(part),part[:,2].mean(),part[:,3].mean(),part[:,3].std(ddof=1)])
    write(dest/"summary.csv",["seed","episodes","mean_length","mean_return","episode_sd"],results)
    print("Random control seed mean return:", np.mean(np.array(results)[:,3]), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.traces:
        with (OUT/"episodes.csv").open() as f:
            rows=[[float(v) for v in row] for row in list(csv.reader(f))[1:]]
    else:
        rows=run()
    if args.verify:
        from scripts.verify import check_table
        with tempfile.TemporaryDirectory() as folder:
            dest=Path(folder)
            summarize(rows,dest)
            check_table(dest/"summary.csv",OUT/"summary.csv")
            if not args.traces:
                write(dest/"episodes.csv",["seed","reset","length","return"],rows)
                check_table(dest/"episodes.csv",OUT/"episodes.csv")
        print("Random benchmark verified.")
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        if not args.traces:
            write(OUT/"episodes.csv",["seed","reset","length","return"],rows)
        summarize(rows,OUT)


if __name__ == "__main__":
    main()
