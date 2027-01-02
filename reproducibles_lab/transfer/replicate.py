"""Run the original three isolated CAP588 stages in a fresh directory."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
HASHES = {
    "SOURCE588.json":"80de7802a0fe196255183220f5ca5245fa55f0eb4fb4ab516fe7748f8bf593b8",
    "TARGET588.json":"bedbbdaa6a4d8876d17f0ae2bc446e8a0959221ac020cc9c2337f3b2362f2636",
    "fit/SOURCE_RESULTS.json":"9f1db89fb269c8fd8c9d75138331f9b23200e07fc4a187a0488314cd7ea6062c",
    "fit/EVAL_RESULTS.json":"2bbab5e989f1499d3078de1b12351b96e0b635a09c8f86af8fcedc1f176905a2",
    "fit/SUMMARY588.json":"9662034932c26e4f52ea5eb2155819c028c1885cae6cc34d4106aaf0f78a766a",
}


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    work=Path(tempfile.mkdtemp(prefix="geode-cap588-"))
    print("Results:",work,flush=True)
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for script in ("prepare588.py","train588.py","evaluate588.py"):
        shutil.copyfile(ROOT/script,work/script)
        with (work/(script+".log")).open("w") as log:
            subprocess.run([sys.executable,script],cwd=work,env=env,check=True,stdout=log)
    reference=json.loads((ROOT/"reference.json").read_text())
    result=json.loads((work/"fit/SUMMARY588.json").read_text())
    for arm in ("CE","O","SO","R","RO","analytic"):
        print(arm,sum(r[arm] for r in result["per_seed"].values()),"/ 960")
    mismatches=[]
    for path,digest in HASHES.items():
        actual=hashlib.sha256((work/path).read_bytes()).hexdigest()
        if actual!=digest:
            mismatches.append(path)
            print("Hash mismatch",path,actual)
    if result!=reference or mismatches:
        raise SystemExit("Exact replay failed. Check the version pins and CPU math libraries. Inspect the retained outputs.")
    print("CAP588 exact replay: all five digests and full summary match.")


if __name__=="__main__":
    main()
