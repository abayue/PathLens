"""Download and verify the exact input files listed in the artifact manifest."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
from urllib.parse import quote
from urllib.request import Request, urlopen


REPO = 'abayue/PathLens'
MANIFEST = Path(__file__).resolve().parents[1] / 'data' / 'data-manifest.json'


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(4 * 1024**2), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def matches(path, metadata):
    return (path.is_file() and path.stat().st_size == metadata['bytes']
            and digest(path) == metadata['sha256'])


def checked_path(root, name):
    target = root / name
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Unsafe archive path {name}')
    return target


def download(url, target, metadata, *, token=None):
    if matches(target, metadata):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + '.partial')
    headers = {'User-Agent': 'PathLens-artifact', 'Accept': 'application/octet-stream'}
    request = Request(url, headers=headers)
    if token:
        request.add_unredirected_header('Authorization', 'Bearer ' + token)
    print(f'Downloading {target.name} ({metadata["bytes"]:,} bytes)', flush=True)
    with urlopen(request, timeout=120) as download_stream, temp.open('wb') as handle:
        shutil.copyfileobj(download_stream, handle, length=4 * 1024**2)
    if not matches(temp, metadata):
        raise ValueError(f'Download differs from the paper input digest: {target.name}')
    os.replace(temp, target)


def release_urls(tag):
    token = os.environ.get('GH_TOKEN')
    if token:
        request = Request(f'https://api.github.com/repos/{REPO}/releases/tags/{quote(tag)}',
                          headers={'Accept': 'application/vnd.github+json'})
        request.add_unredirected_header('Authorization', 'Bearer ' + token)
        with urlopen(request, timeout=60) as response:
            assets = json.load(response)['assets']
        return {asset['name']: (asset['url'], token) for asset in assets}
    return {}


def extract_members(archive, output, by_name):
    for item in archive:
        name = item.name.removeprefix('./')
        if name not in by_name:
            continue
        metadata = by_name.pop(name)
        target = checked_path(output, metadata['path'])
        if matches(target, metadata):
            continue
        if not item.isfile() or item.size != metadata['bytes']:
            raise ValueError(f'Unexpected file in archive: {item.name}')
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + '.partial')
        with archive.extractfile(item) as data, temp.open('wb') as written:
            shutil.copyfileobj(data, written, length=4 * 1024**2)
        if not matches(temp, metadata):
            raise ValueError(f'Archive contents failed verification: {item.name}')
        os.replace(temp, target)
    if by_name:
        raise FileNotFoundError(f'Archive is missing {", ".join(by_name)}')


def extract(filename, output, files):
    with tarfile.open(filename, mode='r|gz') as archive:
        extract_members(archive, output, {file['path']: file for file in files})


def prepare(output, source, groups=None):
    with MANIFEST.open(encoding='utf-8') as file:
        manifest = json.load(file)
    urls = None
    tag = manifest['release_tag']
    output.mkdir(parents=True, exist_ok=True)
    for asset in manifest['assets']:
        if groups is not None and asset['group'] not in groups:
            continue
        missing = [item for item in asset['files']
                   if not matches(checked_path(output, item['path']), item)]
        if missing:
            name = asset['name']
            archive = output / '.downloads' / name
            if not matches(archive, asset):
                if source == 'local':
                    raise FileNotFoundError(f'Missing or altered input {missing[0]["path"]}; '
                                            f'provide the verified archive {archive}')
                url = f'https://github.com/{REPO}/releases/download/{quote(tag)}/{quote(name)}'
                if urls is None:
                    urls = release_urls(tag)
                url, token = urls.get(name, (url, None))
                download(url, archive, asset, token=token)
            extract(archive, output, missing)
        print('Verified', asset['name'], flush=True)
