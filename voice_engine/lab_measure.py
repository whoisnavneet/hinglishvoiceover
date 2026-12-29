"""Portable process wall/CPU/peak RSS wrapper, using only stdlib."""
import json
import resource
from pathlib import Path
import subprocess
import sys
import time

def main():
    if len(sys.argv)<4 or sys.argv[2]!="--":
        raise SystemExit("usage: lab_measure OUTPUT -- COMMAND ...")
    dest=Path(sys.argv[1])
    before=resource.getrusage(resource.RUSAGE_CHILDREN)
    start=time.monotonic()
    result=subprocess.run(sys.argv[3:],check=False)
    after=resource.getrusage(resource.RUSAGE_CHILDREN)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps({"wall_seconds":round(time.monotonic()-start,3),
         "user_cpu_seconds":round(after.ru_utime-before.ru_utime,3),
         "system_cpu_seconds":round(after.ru_stime-before.ru_stime,3),
         "peak_rss_kib":after.ru_maxrss,"exit_code":result.returncode},indent=2))
    raise SystemExit(result.returncode)
if __name__=="__main__": main()
