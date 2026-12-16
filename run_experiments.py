"""Train every strategy with several seeds, then evaluate. Works on Windows, Mac and Linux.

Usage: python run_experiments.py            (3 seeds)
       python run_experiments.py --seeds 5
"""
import argparse
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, default=3)
parser.add_argument("--epochs", type=int, default=10)
args = parser.parse_args()

for strategy in ["none", "weights", "oversample"]:
    for seed in range(args.seeds):
        subprocess.run([sys.executable, "train.py", "--strategy", strategy,
                        "--seed", str(seed), "--epochs", str(args.epochs)], check=True)

subprocess.run([sys.executable, "evaluate.py", "--split", "test"], check=True)
