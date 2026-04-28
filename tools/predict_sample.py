import sys
import json
from pathlib import Path
import requests

if len(sys.argv) > 1:
    p = Path(sys.argv[1])
else:
    # fallback: find first wav under data/raw
    root = Path(__file__).resolve().parents[1] / "data"
    p = None
    for ext in ("wav", "mp3"):
        for f in root.rglob(f"*.{ext}"):
            p = f
            break
        if p:
            break

if p is None or not p.exists():
    print("No audio file found to test.")
    sys.exit(2)

url = "http://127.0.0.1:5000/api/predict"
print(f"Using file: {p}")
with open(p, "rb") as fh:
    files = {"audio": (p.name, fh, "audio/wav")}
    try:
        resp = requests.post(url, files=files, timeout=30)
        print("HTTP", resp.status_code)
        try:
            print(json.dumps(resp.json(), indent=2))
        except Exception:
            print(resp.text)
    except Exception as e:
        print("Request failed:", e)
