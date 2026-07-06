"""
convert_gdpr_chunks.py

Converts a GDPR JSONL file (one article per line) into a chunked JSONL file
ready for loading into a vector store.

Input JSONL format (one JSON object per line):
  {
    "input_text": "Article 1 Subject-matter and objectives",
    "output_text": "1. This Regulation lays down rules relating to..."
  }

Output JSONL format (one JSON object per line):
  {
    "article_id": "Article 1",
    "article_title": "Subject-matter and objectives",
    "chapter": "",
    "source_regulation": "GDPR",
    "article_content": "1. This Regulation lays down rules relating to...",
    "compliance_triggers": [],
    "cross_references": [],
    "embedded_cross_reference_content": {},
    "risk_indicators": {
      "severity": ""
    }
  }

Usage:
  python convert_gdpr_chunks.py input.jsonl output.jsonl

  Or edit the INPUT_FILE and OUTPUT_FILE constants below and run:
  python convert_gdpr_chunks.py
"""

import json
import sys
import re
import os


# ── Configuration ─────────────────────────────────────────────────────────────
# Edit these if you want to run without command-line arguments
INPUT_FILE  = "/Users/x.yan/AntiGravity/Capstone_project/articles.jsonl"
OUTPUT_FILE = "/Users/x.yan/AntiGravity/Capstone_project/GDPR_articles_chunked.jsonl"
# ──────────────────────────────────────────────────────────────────────────────


def parse_article_id_and_title(input_text: str) -> tuple[str, str]:
    """
    Splits the input_text field into article_id and article_title.

    Examples:
      "Article 1 Subject-matter and objectives"
        -> ("Article 1", "Subject-matter and objectives")

      "Article 22 Automated individual decision-making, including profiling"
        -> ("Article 22", "Automated individual decision-making, including profiling")

      "Article 4 Definitions"
        -> ("Article 4", "Definitions")
    """
    # Match "Article" followed by a number, then capture everything after as the title
    match = re.match(r"^(Article\s+\d+)\s*(.*)", input_text.strip(), re.IGNORECASE)

    if match:
        article_id    = match.group(1).strip()   # e.g. "Article 22"
        article_title = match.group(2).strip()   # e.g. "Automated individual decision-making..."
        return article_id, article_title

    # Fallback: if the format is unexpected, use the whole string as the ID
    # and leave the title empty so you can spot and fix it manually
    print(f"  WARNING: Could not parse article ID from: '{input_text}' — storing as-is")
    return input_text.strip(), ""


def convert_line(raw: dict) -> dict:
    """
    Converts a single input JSONL object into the chunk format.
    """
    input_text  = raw.get("input-text",  "").strip()
    output_text = raw.get("output-text", "").strip()

    article_id, article_title = parse_article_id_and_title(input_text)

    return {
        "article_id":                    article_id,
        "article_title":                 article_title,
        "chapter":                       "",           # fill in manually later
        "source_regulation":             "GDPR",
        "article_content":               output_text,
        "compliance_triggers":           [],           # fill in manually later
        "cross_references":              [],           # fill in manually later
        "embedded_cross_reference_content": {},        # fill in manually later
        "risk_indicators": {
            "severity": ""                            # fill in manually later
        }
    }


def convert_file(input_path: str, output_path: str) -> None:
    """
    Reads the input JSONL file line by line, converts each article,
    and writes the result to the output JSONL file.
    """
    if not os.path.exists(input_path):
        print(f"ERROR: Input file not found: '{input_path}'")
        print("       Check the file path and try again.")
        sys.exit(1)

    converted   = []
    errors      = []
    line_number = 0

    print(f"\nReading: {input_path}")

    with open(input_path, "r", encoding="utf-8") as infile:
        for line in infile:
            line_number += 1
            line = line.strip()

            # Skip blank lines
            if not line:
                continue

            try:
                raw   = json.loads(line)
                chunk = convert_line(raw)
                converted.append(chunk)
            except json.JSONDecodeError as e:
                errors.append((line_number, str(e)))
                print(f"  WARNING: Line {line_number} is not valid JSON — skipping. Error: {e}")

    # ── Write output ───────────────────────────────────────────────────────────
    print(f"\nWriting: {output_path}")

    with open(output_path, "w", encoding="utf-8") as outfile:
        for chunk in converted:
            # Each chunk on its own line — standard JSONL format
            outfile.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"  Conversion complete")
    print(f"  Articles converted : {len(converted)}")
    print(f"  Lines with errors  : {len(errors)}")
    print(f"  Output file        : {output_path}")
    print("="*55)

    if converted:
        print("\nFirst 5 article IDs in output:")
        for chunk in converted[:5]:
            print(f"  {chunk['article_id']:12}  {chunk['article_title'][:55]}")

    if errors:
        print(f"\nLines that failed to parse (check these manually):")
        for line_num, err in errors:
            print(f"  Line {line_num}: {err}")

    print("\nNext steps:")
    print("  1. Open the output JSONL and spot-check 3-4 articles")
    print("  2. Fill in compliance_triggers for Tier 1 articles")
    print("  3. Fill in cross_references and embedded_cross_reference_content")
    print("     for Articles 22, 6, 9 (the three critical ones)")
    print("  4. Load into the GDPR vector store with text-embedding-004")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Allow overriding file paths via command-line arguments
    if len(sys.argv) == 3:
        input_path  = sys.argv[1]
        output_path = sys.argv[2]
    elif len(sys.argv) == 1:
        input_path  = INPUT_FILE
        output_path = OUTPUT_FILE
    else:
        print("Usage:  python convert_gdpr_chunks.py input.jsonl output.jsonl")
        print("   Or:  edit INPUT_FILE and OUTPUT_FILE in the script and run without arguments")
        sys.exit(1)

    convert_file(input_path, output_path)