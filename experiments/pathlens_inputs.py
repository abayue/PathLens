"""Resolve archived paths in the verified input directory."""
import os
from pathlib import Path, PurePosixPath


HERE = Path(__file__).resolve().parent
FROZEN_SRC = HERE / 'frozen'
DATA = Path(os.environ['PATHLENS_INPUTS'])
ENGINE = Path(os.environ['PATHLENS_ENGINE'])
ARCHIVED_ROOT = PurePosixPath('/root/autodl-tmp')


def relative(name):
    path = PurePosixPath(name)
    if path.is_absolute():
        path = path.relative_to(ARCHIVED_ROOT)
    if '..' in path.parts:
        raise ValueError(f'Unsafe data path: {name}')
    return Path(*path.parts)


def resolve(name):
    path = relative(name)
    source = FROZEN_SRC / path
    return source if source.is_file() else DATA / path
