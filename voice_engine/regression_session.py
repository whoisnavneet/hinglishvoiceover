"""Bounded interactive regression tests, with one ephemeral Modal app per case."""
import os
import subprocess
import sys
import time
import requests
from voice_engine.studio import callback


def run():
    budget = max(0, int(os.environ['TEST_STARTED']) + 3585 - time.time())
    stop = time.monotonic() + budget
    failed = 0
    tested = 0
    retries = 0
    try:
        while time.monotonic() < stop:
            try:
                item = callback('poll', {'cap': int(stop-time.monotonic())})
                retries = 0
            except (requests.RequestException, RuntimeError):
                retries += 1
                if retries >= 3:
                    raise
                time.sleep(3)
                continue
            if item.get('done'):
                break
            stop = min(stop, time.monotonic() + item['remaining'])
            if not item.get('job'):
                time.sleep(min(4, max(0, stop-time.monotonic())))
                continue
            tested += 1
            try:
                proc = subprocess.run([sys.executable, '-m', 'voice_engine.studio'],
                                      env={**os.environ, 'JOB_ID': item['job']},
                                      timeout=max(0.1, stop-time.monotonic()))
                failed += int(proc.returncode != 0)
            except subprocess.TimeoutExpired:
                failed += 1
                break
    finally:
        callback('close')
        print(f'{tested} voice cases, {failed} failures')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    run()
