"""Generate narration only. The editor receives timings and WAV via artifact."""
import json
import os
import tempfile
from pathlib import Path
from voice_engine.reel import generate, load_edition, merge, stamp


def prepare(day):
    folder = Path('output') / day
    folder.mkdir(parents=True)
    source = Path('news') / day / 'narration.json'
    (folder / 'reel.json').write_bytes(source.read_bytes())
    parts = load_edition(folder)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        generate(parts, tmp)
        times = merge(parts, tmp, folder / 'audio.wav')
    (folder / 'timings.json').write_text(json.dumps(times))
    (folder / 'script.txt').write_text('\n\n'.join(p['text'] for p in parts), encoding='utf-8')
    sources = [p['title'] + '\n' + p['url'] for p in parts[1:6]]
    (folder / 'sources.txt').write_text('\n\n'.join(sources), encoding='utf-8')
    captions = []
    for part, (start, end) in zip(parts, times):
        groups = []
        for word in part['text'].split():
            if not groups or len(groups[-1].split()) >= 5 or len(groups[-1])+len(word) >= 30:
                groups.append(word)
            else:
                groups[-1] += ' ' + word
        left = start
        total = sum(map(len, groups))
        for line in groups:
            right = left + (end-start)*len(line)/total
            captions.append(f'{len(captions)+1}\n{stamp(left,True)} --> {stamp(right,True)}\n{line}\n')
            left = right
    (folder / 'captions.srt').write_text('\n'.join(captions), encoding='utf-8')


if __name__ == '__main__':
    prepare(os.environ['EDITION'])
