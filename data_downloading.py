import time
from sec_edgar_downloader import Downloader

from config import ORIGINAL_DATA_DIR

TICKERS = [
    "CPRT", "CTAS", "FRT", "JKHY", "LVS",
    "NVR", "SATS", "TECH", "ULTA"
]

START_YEAR: int = 2010
END_YEAR: int = 2020  # exclusive


def download_filings(tickers: list[str], start_year: int, end_year: int) -> None:
    """
    Download 10-K filings for each ticker for each year in [start_year, end_year)
    into ORIGINAL_DATA_DIR.
    """
    dl = Downloader("studentproject", "student@university.edu", ORIGINAL_DATA_DIR)

    for ticker in tickers:
        print(f"\nDownloading 10-Ks for {ticker}...", flush=True)
        try:
            dl.get(
                "10-K",
                ticker,
                after=f"{start_year}-01-01",
                before=f"{end_year}-12-31",
            )
            print(f"  Done: {ticker}", flush=True)
        except Exception as e:
            print(f"  Error downloading {ticker}: {e}", flush=True)

        # Be polite to the SEC — avoid hammering the endpoint
        time.sleep(1)


if __name__ == "__main__":
    print(f"Downloading 10-K filings for {len(TICKERS)} tickers "
          f"({START_YEAR}–{END_YEAR - 1})...\n")
    download_filings(TICKERS, START_YEAR, END_YEAR)
    print("\nAll downloads complete.")
    print(f"Files saved to: {ORIGINAL_DATA_DIR}")