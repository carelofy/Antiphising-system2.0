from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import io
import zipfile
import pandas as pd
import requests

from retriever import fetch_website
from features import extract_features, FEATURE_COLUMNS

DATA_DIR = Path("data")
OUTPUT_CSV = DATA_DIR / "phishing_dataset.csv"

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# Local Nigerian & institutional sites to strengthen your defense demo
LOCAL_LEGIT_URLS = [
    "https://cbn.gov.ng",
    "https://nitda.gov.ng",
    "https://nuc.edu.ng",
    "https://jamb.gov.ng",
    "https://unilag.edu.ng",
    "https://ui.edu.ng",
    "https://oauife.edu.ng",
    "https://unn.edu.ng",
    "https://abu.edu.ng",
    "https://gtbank.com",
    "https://zenithbank.com",
    "https://accessbankplc.com",
    "https://firstbanknigeria.com",
    "https://ubagroup.com",
    "https://paystack.com",
    "https://flutterwave.com",
    "https://interswitchgroup.com",
    "https://premiumtimesng.com",
    "https://channelstv.com",
    ]


def fetch_tranco_legitimate_urls(limit: int = 600) -> list[str]:
    """Download top legitimate domains directly from Tranco's daily list."""
    urls = list(LOCAL_LEGIT_URLS)
    try:
        print("Downloading Tranco top legitimate domains list...")
        resp = requests.get("https://tranco-list.eu", headers=HEADERS, timeout=25)
        if resp.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_name = zf.namelist()[0]
                with zf.open(csv_name) as f:
                    # Read top 2000 rows to have plenty of reachable HTTPS sites
                    df = pd.read_csv(f, header=None, nrows=2000)
                    for domain in df[1].dropna().astype(str):
                        candidate = f"https://www.{domain.strip()}"
                        if candidate not in urls:
                            urls.append(candidate)
                        if len(urls) >= limit:
                            break
            print(f"  -> Loaded {len(urls)} candidate legitimate URLs.")
    except Exception as exc:
        print(f"  -> Tranco fetch warning: {exc}")
    return urls[:limit]


def fetch_phishing_urls(limit: int = 1200) -> list[str]:
    """Download active phishing URLs from Phishing.Database."""
    urls = []
    raw_url = "https://raw." + "://githubusercontent.com"
    try:
        print("Downloading active phishing URLs...")
        resp = requests.get(raw_url, headers=HEADERS, timeout=25)
        if resp.status_code == 200:
            for line in resp.text.splitlines():
                line = line.strip()
                if line.startswith(("http://", "https://")) and line not in urls:
                    urls.append(line)
                if len(urls) >= limit:
                    break
            print(f"  -> Loaded {len(urls)} candidate phishing URLs.")
    except Exception as exc:
        print(f"  -> Phishing feed warning: {exc}")
    return urls[:limit]


def scrape_one(url: str, label: int) -> dict | None:
    res = fetch_website(url)
    if not res.success:
        return None
    ok, feats, _ = extract_features(res.final_url, res.headers, res.html_content, res.redirect_count)
    if not ok or feats is None:
        return None
    row = {"url": url, "label": label}
    row.update(feats)
    return row


def expand_dataset(target_per_class: int = 300, workers: int = 20) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_CSV.exists():
        df = pd.read_csv(OUTPUT_CSV)
        seen_urls = set(df["url"].tolist())
        legit_count = int((df["label"] == 0).sum())
        phish_count = int((df["label"] == 1).sum())
    else:
        df = pd.DataFrame(columns=["url"] + FEATURE_COLUMNS + ["label"])
        seen_urls = set()
        legit_count = 0
        phish_count = 0

    print(f"Starting counts -> Legitimate: {legit_count}/{target_per_class} | Phishing: {phish_count}/{target_per_class}")

    need_legit = max(0, target_per_class - legit_count)
    need_phish = max(0, target_per_class - phish_count)

    tasks = []
    if need_legit > 0:
        legit_candidates = [u for u in fetch_tranco_legitimate_urls(need_legit * 3) if u not in seen_urls]
        tasks.extend((u, 0) for u in legit_candidates)
    if need_phish > 0:
        phish_candidates = [u for u in fetch_phishing_urls(need_phish * 5) if u not in seen_urls]
        tasks.extend((u, 1) for u in phish_candidates)

    if not tasks:
        print("Dataset already meets or exceeds target size!")
        return

    new_rows = []
    added_legit = 0
    added_phish = 0

    print(f"Scraping {len(tasks)} candidate URLs with {workers} workers...")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(scrape_one, u, lbl): (u, lbl) for u, lbl in tasks}
        for future in as_completed(futures):
            if added_legit >= need_legit and added_phish >= need_phish:
                break
            _, lbl = futures[future]
            try:
                row = future.result()
                if row is not None:
                    if lbl == 0 and added_legit < need_legit:
                        new_rows.append(row)
                        added_legit += 1
                    elif lbl == 1 and added_phish < need_phish:
                        new_rows.append(row)
                        added_phish += 1

                    if (added_legit + added_phish) % 20 == 0:
                        print(
                            f"Progress -> Legitimate: {legit_count + added_legit}/{target_per_class} | "
                            f"Phishing: {phish_count + added_phish}/{target_per_class}"
                        )
            except Exception:
                continue

    if new_rows:
        ordered_cols = ["url"] + FEATURE_COLUMNS + ["label"]
        new_df = pd.DataFrame(new_rows)[ordered_cols]
        combined = pd.concat([df, new_df], ignore_index=True)
        combined.to_csv(OUTPUT_CSV, index=False)

        print("\n=== Dataset Expansion Complete ===")
        print(f"Total Rows: {len(combined)}")
        print(f"Legitimate (0): {(combined['label'] == 0).sum()} | Phishing (1): {(combined['label'] == 1).sum()}")


if __name__ == "__main__":
    # Collects up to 300 Legitimate + 300 Phishing = 600 total rows
    expand_dataset(target_per_class=300, workers=20)
