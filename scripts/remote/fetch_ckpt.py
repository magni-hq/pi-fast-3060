"""Download a public openpi checkpoint from gs://openpi-assets via the GCS JSON API (stdlib only).

    python fetch_ckpt.py pi05_libero /workspace/ckpt
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BUCKET = "openpi-assets"


def list_objects(prefix):
    items, token = [], None
    while True:
        q = {"prefix": prefix, "fields": "items(name,size),nextPageToken"}
        if token:
            q["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode(q)
        d = json.load(urllib.request.urlopen(url))
        items += d.get("items", [])
        token = d.get("nextPageToken")
        if not token:
            return items


def fetch(obj, prefix, dest):
    rel = obj["name"][len(prefix):]
    path = os.path.join(dest, rel)
    if os.path.exists(path) and os.path.getsize(path) == int(obj["size"]):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f"https://storage.googleapis.com/{BUCKET}/" + urllib.parse.quote(obj["name"])
    tmp = path + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    os.replace(tmp, path)


def main():
    name, root = sys.argv[1], sys.argv[2]
    prefix = f"checkpoints/{name}/"
    objs = list_objects(prefix)
    total = sum(int(o["size"]) for o in objs)
    print(f"{name}: {len(objs)} files, {total / 1e9:.2f} GB", flush=True)
    dest = os.path.join(root, name)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda o: fetch(o, prefix, dest), objs))
    print("done", dest, flush=True)


if __name__ == "__main__":
    main()
