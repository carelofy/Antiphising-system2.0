from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import requests

from retriever import fetch_website
from features import extract_features, FEATURE_COLUMNS

DATA_DIR = Path("data")
OUTPUT_CSV = DATA_DIR / "phishing_dataset.csv"

FEED_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


def fetch_phishing_feed(limit: int = 400) -> list[str]:
    """Download active phishing URLs from PhishStats API and GitHub raw mirrors."""
    urls = []

    # Source 1: PhishStats live API (returns JSON list with 'url' field)
    try:
        api_url = "https://phishstats.info"
        print("Checking PhishStats live API...")
        resp = requests.get(api_url, headers=FEED_HEADERS, timeout=20)
        if resp.status_code == 200:
            records = resp.json()
            for item in records:
                u = str(item.get("url", "")).strip()
                if u.startswith(("http://", "https://")) and u not in urls:
                    urls.append(u)
            print(f"  -> Found {len(urls)} URLs from PhishStats.")
    except Exception as exc:
        print(f"  -> PhishStats API skipped: {exc}")

    # Source 2: GitHub raw phishing feeds (constructed cleanly to avoid URL truncation)
    raw_host = "https://raw." + "githubusercontent.com"
    github_paths = [
        "/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE-today.txt",
        "/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt",
        "/openphish/public_feed/refs/heads/main/feed.txt",
    ]

    for path in github_paths:
        if len(urls) >= limit:
            break
        feed_url = raw_host + path
        try:
            print(f"Checking feed: {feed_url} ...")
            resp = requests.get(feed_url, headers=FEED_HEADERS, timeout=20)
            if resp.status_code == 200:
                before = len(urls)
                for line in resp.text.splitlines():
                    line = line.strip()
                    if line.startswith(("http://", "https://")) and line not in urls:
                        urls.append(line)
                    if len(urls) >= limit:
                        break
                print(f"  -> Found {len(urls) - before} URLs from this feed.")
            else:
                print(f"  -> Returned status {resp.status_code}")
        except Exception as exc:
            print(f"  -> Feed skipped: {exc}")

    return urls[:limit]


def process_single_url(url: str, label: int) -> dict | None:
    """Retrieve a single URL using retriever.py and extract features via features.py."""
    retrieval = fetch_website(url)
    if not retrieval.success:
        return None

    ok, feats, _ = extract_features(
        url=retrieval.final_url,
        headers=retrieval.headers,
        html_content=retrieval.html_content,
        redirect_count=retrieval.redirect_count,
    )
    if not ok or feats is None:
        return None

    row = {"url": url, "label": label}
    row.update(feats)
    return row


def append_phishing_rows(target_phishing_count: int = 70, workers: int = 20) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing legitimate rows if already collected
    if OUTPUT_CSV.exists():
        existing_df = pd.read_csv(OUTPUT_CSV)
        existing_urls = set(existing_df["url"].tolist())
        current_phish = int((existing_df["label"] == 1).sum())
        current_legit = int((existing_df["label"] == 0).sum())
        print(f"Loaded existing dataset: {current_legit} Legitimate, {current_phish} Phishing.")
    else:
        existing_df = pd.DataFrame(columns=["url"] + FEATURE_COLUMNS + ["label"])
        existing_urls = set()
        current_phish = 0
        current_legit = 0

    needed = max(0, target_phishing_count - current_phish)
    if needed == 0:
        print("Target phishing count already reached!")
        return

    # Fetch extra buffer because many active phishing links get taken down quickly
    phishing_urls = [
        u for u in fetch_phishing_feed(limit=needed * 6) if u not in existing_urls
    ]
    print(f"Candidate phishing URLs to test: {len(phishing_urls)}")

    new_rows = []
    collected = 0

    print(f"Scraping live phishing sites using {workers} concurrent workers...")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(process_single_url, u, 1): u for u in phishing_urls}
        for future in as_completed(future_map):
            if collected >= needed:
                break
            try:
                result = future.result()
                if result is not None:
                    new_rows.append(result)
                    collected += 1
                    if collected % 10 == 0 or collected == needed:
                        print(f"Collected {collected}/{needed} live phishing rows...")
            except Exception:
                continue

    if new_rows:
        ordered_cols = ["url"] + FEATURE_COLUMNS + ["label"]
        new_df = pd.DataFrame(new_rows)[ordered_cols]
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        combined_df.to_csv(OUTPUT_CSV, index=False)

        final_phish = int((combined_df["label"] == 1).sum())
        final_legit = int((combined_df["label"] == 0).sum())
        print("\n--- Dataset Update Complete ---")
        print(f"Saved to: {OUTPUT_CSV}")
        print(f"Total rows: {len(combined_df)} | Phishing (1): {final_phish} | Legitimate (0): {final_legit}")
    else:
        print("Could not retrieve live HTML from the tested phishing URLs.")


if __name__ == "__main__":
    # Match the ~69 legitimate rows you already collected for a balanced 50/50 dataset
    append_phishing_rows(target_phishing_count=70, workers=20)
