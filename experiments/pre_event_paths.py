"""Rebuild the two pre-event path sets from their original RIPE RIS MRT inputs."""
from datetime import datetime, timezone
import os
import shutil
import subprocess

from fetch_data import checked_path, matches


GROUPS = {
    'upx2025': ('2025-02-11T18:16:00', 'pathprob-generalize-20261019/data/'
                'models_original_behavior/upx2025/pre_event_paths.txt', 2259714),
    'as7713_20260407': ('2026-04-07T18:15:00', 'pathtree-event-study-20261028/events/'
                       'as7713_20260407/data/models_original_behavior/'
                       'as7713_20260407/pre_event_paths.txt', 2273268),
}


def accept(line, before):
    fields = line.rstrip('\n').split('|')
    if len(fields) < 7 or fields[2] not in ('A', 'B') or '/' not in fields[5]:
        return None
    try:
        timestamp = float(fields[1])
        raw = tuple(map(int, fields[6].split()))
    except ValueError:
        return None
    if not 0 <= timestamp < before or any(not 0 < asn < 4294967295 for asn in raw):
        return None
    path = tuple(asn for i, asn in enumerate(raw) if not i or asn != raw[i-1])
    if len(path) >= 2 and len(set(path)) == len(path):
        return path
    return None


def materialize(output, raw_files, packaged_files):
    lookup = {entry['path']: entry for entry in packaged_files}
    decoder = os.environ.get('PATHLENS_BGPDUMP') or shutil.which('bgpdump')
    for name, (cutoff, destination, expected_count) in GROUPS.items():
        path = checked_path(output, destination)
        entry = lookup[destination]
        if matches(path, entry):
            continue
        if not decoder:
            raise FileNotFoundError('Install bgpdump or set PATHLENS_BGPDUMP to decode the MRT inputs.')
        selected = [file for file in raw_files if f'/{name}/' in file['path']]
        if len(selected) != 3:
            raise ValueError(f'{name}: expected exactly three archived MRT inputs')
        bound = datetime.fromisoformat(cutoff).replace(tzinfo=timezone.utc).timestamp()
        paths = set()
        for file in selected:
            input_file = checked_path(output, file['path'])
            with subprocess.Popen([decoder, '-m', str(input_file)], text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
                for line in process.stdout:
                    accepted = accept(line, bound)
                    if accepted is not None:
                        paths.add(accepted)
                if process.wait():
                    raise RuntimeError(f'bgpdump failed on {input_file.name}')
        if len(paths) != expected_count:
            raise ValueError(f'{name}: got {len(paths):,} distinct paths, expected {expected_count:,}')
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix('.partial')
        with staged.open('w', encoding='utf-8', newline='\n') as target:
            for row in sorted(paths):
                target.write('|'.join(map(str, row))+' 1\n')
        if not matches(staged, entry):
            raise ValueError(f'{name}: reconstructed paths differ from the paper inputs')
        os.replace(staged, path)
        print(f'Verified {name}: {len(paths):,} paths from MRT', flush=True)
