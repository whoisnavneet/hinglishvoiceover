"""GitHub summary: measure client stages without misrepresenting bills."""
import json
import os
from pathlib import Path
import time
def time_metrics(path):
    if not path.exists(): return None
    return json.loads(path.read_text())
if __name__=="__main__":
    root=Path(os.environ["RUNNER_TEMP"])/"voice-lab-metrics"
    root.mkdir(exist_ok=True)
    data={"runner_elapsed_until_summary_seconds":round(time.time()-float(os.environ["LAB_STARTED"]),3),
          "dependency_cache_hit":os.environ.get("LAB_CACHE_HIT")=="true",
          "dependency_cache_status":os.environ.get("LAB_CACHE_HIT","not-applicable"),
          "install":time_metrics(root/"install.time"),"benchmark":time_metrics(root/"benchmark.time"),
          "cpu_tests":time_metrics(root/"tests.time"),
          "github_actual_billed_cost_usd":None,"modal_actual_billed_cost_usd":None,
          "note":"GitHub elapsed excludes final cache/artifact upload; use exact job times and Modal billing receipt for actual cost."}
    (root/"runner.json").write_text(json.dumps(data,indent=2)+"\n")
    text="### Voice lab resource measurements\n\n```json\n"+json.dumps(data,indent=2)+"\n```\n"
    for p in sorted(root.glob("benchmark-*.json")):
        text+="\n```json\n"+p.read_text()+"\n```\n"
    with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as out: out.write(text)
    print(json.dumps(data,indent=2))
