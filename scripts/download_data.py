from pathlib import Path
import hashlib
import time
import pandas as pd
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "georges": ROOT / "data" / "georges.csv",
    "non_georges": ROOT / "data" / "non_georges.csv",
}
OUT = ROOT / "data" / "raw"
ERRORS = []

def download_class(class_name, csv_path):
    urls = pd.read_csv(csv_path, header=None).iloc[:, 0].dropna().astype(str).tolist()
    target = OUT / class_name
    target.mkdir(parents=True, exist_ok=True)
    for index, url in enumerate(tqdm(urls, desc=class_name)):
        ext = Path(url.split("?")[0]).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            ext = ".jpg"
        name = f"{index:05d}_{hashlib.sha1(url.encode()).hexdigest()[:10]}{ext}"
        path = target / name
        if path.exists() and path.stat().st_size > 0:
            continue
        error = None
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                if not content_type.startswith("image/"):
                    raise ValueError(f"Unexpected content-type: {content_type}")
                path.write_bytes(response.content)
                break
            except Exception as exc:
                error = str(exc)
                time.sleep(1.5 * (attempt + 1))
        else:
            ERRORS.append({"class": class_name, "url": url, "error": error})

if __name__ == "__main__":
    for class_name, csv_path in SOURCES.items():
        download_class(class_name, csv_path)
    report = ROOT / "reports"
    report.mkdir(exist_ok=True)
    pd.DataFrame(ERRORS).to_csv(report / "download_errors.csv", index=False)
    print(f"Download complete. Failed URLs: {len(ERRORS)}. See reports/download_errors.csv")
