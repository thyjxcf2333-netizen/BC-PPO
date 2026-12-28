"""Local development batch. Run only after the G2 smoke checks have passed."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from coupling.features import VARIANTS
from experiments.scenarios import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--jobs",type=int,choices=(1,2,3),default=3)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=args.resume,parents=True)
    cfg = config()

    def invoke(log,*cmd):
        with (root/(log+".log")).open("a",encoding="utf8") as log_file:
            result = subprocess.run([sys.executable,"-u",*cmd],stdout=log_file,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"see {log}.log (exit {result.returncode})")

    def train(mode):
        completed = root/mode/"completed.json"
        if args.resume and completed.exists():
            if json.loads(completed.read_text())["events"]!=cfg["dev_events"]:
                raise RuntimeError("unexpected budget")
            return
        extra = ["--resume"] if args.resume and (root/mode/"latest.pt").exists() else []
        invoke(mode,"train.py","--mode",mode,"--output",str(root),*extra)

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(train,m) for m in VARIANTS]
        for f in futures:
            f.result()
    invoke("paired","evaluate.py","--runs",str(root),"--out",str(root/"paired"))
    print("All development runs and paired diagnostics complete.")


if __name__ == "__main__":
    main()
