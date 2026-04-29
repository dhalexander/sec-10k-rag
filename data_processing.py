import os
import re
from bs4 import BeautifulSoup

from config import ORIGINAL_DATA_DIR, PROCESSED_DATA_DIR

FILINGS_DIR = os.path.join(ORIGINAL_DATA_DIR, "sec-edgar-filings")


def extract_10k_html(raw_text: str) -> str:
    """
    Extract the HTML content of the 10-K document from the SGML wrapper.
    Returns the raw HTML string of the first <DOCUMENT> block with TYPE=10-K.
    """
    # Find the first DOCUMENT block with TYPE 10-K
    doc_pattern = re.compile(
        r"<DOCUMENT>(.*?)</DOCUMENT>",
        re.DOTALL
    )
    for match in doc_pattern.finditer(raw_text):
        block = match.group(1)
        type_match = re.search(r"<TYPE>(\S+)", block)
        if type_match and type_match.group(1).startswith("10-K"):
            return block
    return ""


def clean_html_to_text(html: str) -> str:
    """
    Convert HTML content to clean plain text.
    - Removes scripts, styles, and other non-content tags
    - Preserves meaningful whitespace and structure
    - Removes excessive blank lines
    """
    soup = BeautifulSoup(html, "lxml")

    # Remove non-content tags
    for tag in soup(["script", "style", "meta", "link", "header", "footer"]):
        tag.decompose()

    # Get text with whitespace between elements
    text = soup.get_text(separator="\n")

    # Clean up whitespace
    lines = [line.strip() for line in text.splitlines()]

    # Remove excessive blank lines (keep max 2 consecutive)
    cleaned_lines = []
    blank_count = 0
    for line in lines:
        if line == "":
            blank_count += 1
            if blank_count <= 2:
                cleaned_lines.append(line)
        else:
            blank_count = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def get_filing_year(raw_text: str) -> str | None:
    """
    Extract the fiscal year from the CONFORMED PERIOD OF REPORT field.
    Format is YYYYMMDD, we extract YYYY.
    """
    match = re.search(r"CONFORMED PERIOD OF REPORT:\s*(\d{4})", raw_text)
    if match:
        return match.group(1)
    return None


def process_ticker(ticker: str) -> None:
    """Process all 10-K filings for a given ticker."""
    ticker_dir = os.path.join(FILINGS_DIR, ticker, "10-K")
    if not os.path.exists(ticker_dir):
        print(f"  No filings found for {ticker}, skipping.")
        return

    accession_dirs = sorted(os.listdir(ticker_dir))
    processed_years = set()

    for accession in accession_dirs:
        filing_path = os.path.join(ticker_dir, accession, "full-submission.txt")
        if not os.path.exists(filing_path):
            continue

        with open(filing_path, "r", encoding="utf-8", errors="replace") as f:
            raw_text = f.read()

        # Get fiscal year
        year = get_filing_year(raw_text)
        if not year:
            print(f"    Could not determine year for {accession}, skipping.")
            continue

        # Skip if we already processed this year (keep first filing found)
        if year in processed_years:
            print(f"    Year {year} already processed, skipping {accession}.")
            continue

        # Extract and clean the 10-K document
        html_block = extract_10k_html(raw_text)
        if not html_block:
            print(f"    No 10-K HTML found in {accession}, skipping.")
            continue

        clean_text = clean_html_to_text(html_block)
        if len(clean_text) < 1000:
            print(f"    Extracted text too short for {accession}, skipping.")
            continue

        # Save to processed directory
        out_dir = os.path.join(PROCESSED_DATA_DIR, f"{ticker}_{year}")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "content.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(clean_text)

        processed_years.add(year)
        print(f"    Saved {ticker}_{year} ({len(clean_text):,} chars)")


if __name__ == "__main__":
    tickers = [
        "CPRT", "CTAS", "FRT", "JKHY", "LVS",
        "NVR", "SATS", "TECH", "ULTA"
    ]

    for ticker in tickers:
        print(f"\nProcessing {ticker}...")
        process_ticker(ticker)

    print("\nAll processing complete.")
    print(f"Output saved to: {PROCESSED_DATA_DIR}")