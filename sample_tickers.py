import random
import requests
from bs4 import BeautifulSoup

STUDENT_ID: int = 903690601
NUM_TICKERS: int = 10
START_YEAR: int = 2010
END_YEAR: int = 2020  # exclusive

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
SEC_HEADERS = {"User-Agent": "studentproject student@university.edu"}


def get_sp500_tickers() -> list[str]:
    """Fetch S&P 500 tickers from Wikipedia using requests + BeautifulSoup."""
    print("Fetching S&P 500 tickers from Wikipedia...", flush=True)
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    soup = BeautifulSoup(resp.text, "lxml")
    table = soup.find("table", {"id": "constituents"})
    tickers = []
    for row in table.find_all("tr")[1:]:
        cols = row.find_all("td")
        if cols:
            ticker = cols[0].text.strip().replace(".", "-")
            tickers.append(ticker)
    return tickers


def get_cik_map() -> dict[str, str]:
    """Fetch all tickers and their CIKs from SEC EDGAR in one request."""
    print("Fetching CIK map from SEC EDGAR...", flush=True)
    url = "https://www.sec.gov/files/company_tickers.json"
    resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
    data = resp.json()
    return {
        entry["ticker"].upper(): str(entry["cik_str"]).zfill(10)
        for entry in data.values()
    }


def check_filing_history(cik: str, start_year: int, end_year: int) -> bool:
    """
    Check if a CIK has 10-K filings for every year in [start_year, end_year).
    No files are downloaded.
    """
    required_years = set(range(start_year, end_year))
    found_years = set()

    try:
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        resp = requests.get(url, headers=SEC_HEADERS, timeout=15)
        if resp.status_code != 200:
            return False
        data = resp.json()
        filings = data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        dates = filings.get("filingDate", [])
        for form, date in zip(forms, dates):
            if form == "10-K":
                year = int(date[:4])
                found_years.add(year)
        return required_years.issubset(found_years)
    except Exception:
        return False


def sample_tickers(
    sp500_tickers: list[str],
    cik_map: dict[str, str],
    seed: int,
    n: int
) -> list[str]:
    rng = random.Random(seed)
    shuffled = sp500_tickers.copy()
    rng.shuffle(shuffled)

    selected = []
    for ticker in shuffled:
        cik = cik_map.get(ticker.upper())
        if not cik:
            print(f"  {ticker}: no CIK found ✗", flush=True)
            continue
        print(f"  Checking {ticker} (CIK {cik})...", end=" ", flush=True)
        valid = check_filing_history(cik, START_YEAR, END_YEAR)
        if valid:
            selected.append(ticker)
            print(f"✓ ({len(selected)}/{n})")
        else:
            print("✗")
        if len(selected) == n:
            break

    return sorted(selected)


if __name__ == "__main__":
    sp500_tickers = get_sp500_tickers()
    print(f"Found {len(sp500_tickers)} S&P 500 tickers.\n")

    cik_map = get_cik_map()
    print(f"Found {len(cik_map)} CIKs from SEC EDGAR.\n")

    print(f"Sampling {NUM_TICKERS} tickers with seed {STUDENT_ID}...\n")
    sampled = sample_tickers(sp500_tickers, cik_map, STUDENT_ID, NUM_TICKERS)

    print(f"\nFinal sampled tickers ({len(sampled)}):")
    for t in sampled:
        print(f"  {t}")

    with open("sampled_tickers.txt", "w") as f:
        f.write("\n".join(sampled))

    print("\nSaved to sampled_tickers.txt")