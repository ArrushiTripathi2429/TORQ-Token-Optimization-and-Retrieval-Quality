"""
src/ingestion/loader.py

Stage 0, Step 1 of TORQ pipeline: PDF -> raw text, using PyMuPDF only.
No OCR: PDFs must have a real text layer (you can select/copy text in
them). A PDF without one is skipped with a clear message.

Run standalone:
    python -m src.ingestion.loader --input data/raw/ --output data/parsed/
"""

import os
import json
import argparse
from pathlib import Path

import pymupdf  # PyMuPDF

# A real text page has hundreds of characters. Below this average the
# PDF is almost certainly image-only (scanned).
MIN_CHARS_PER_PAGE = 50


def extract_text(pdf_path: str):
    """Returns (text, page_count) using the PDF's own text layer."""
    doc = pymupdf.open(pdf_path)
    pages = [page.get_text() for page in doc]
    doc.close()
    return "\n".join(pages).strip(), len(pages)


def load_pdf(pdf_path: str) -> dict:
    filename = os.path.basename(pdf_path)
    print(f"Loading: {filename}")

    text, page_count = extract_text(pdf_path)
    has_text = len(text) >= MIN_CHARS_PER_PAGE * max(page_count, 1)

    return {
        "filename": filename,
        "text": text,
        "page_count": page_count,
        "char_count": len(text),
        "has_text_layer": has_text,
    }


def load_all_pdfs(input_dir: str, output_dir: str) -> list:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pdf_files = list(input_path.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDFs in {input_dir}\n")

    all_metadata = []
    parsed_count = 0

    for pdf_file in pdf_files:
        try:
            result = load_pdf(str(pdf_file))

            if not result["has_text_layer"]:
                print(f"  SKIPPED: only {result['char_count']} chars in {result['page_count']} pages "
                      f"- looks like a scanned/image-only PDF. Use a PDF with selectable text.")
                all_metadata.append({"source_pdf": result["filename"], "error": "no text layer"})
                continue

            out_txt_path = output_path / f"{pdf_file.stem}.txt"
            with open(out_txt_path, "w", encoding="utf-8") as f:
                f.write(result["text"])

            print(f"  OK: {result['page_count']} pages, {result['char_count']} chars")
            parsed_count += 1
            all_metadata.append({
                "source_pdf": result["filename"],
                "parsed_txt": out_txt_path.name,
                "page_count": result["page_count"],
                "char_count": result["char_count"],
            })

        except Exception as e:
            print(f"  ERROR loading {pdf_file.name}: {e}")
            all_metadata.append({"source_pdf": pdf_file.name, "error": str(e)})

    metadata_path = output_path / "parse_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Parsed {parsed_count}/{len(pdf_files)} PDFs into {output_dir}")
    return all_metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from policy PDFs (no OCR)")
    parser.add_argument("--input", type=str, required=True, help="Folder with raw PDFs (e.g. data/raw/)")
    parser.add_argument("--output", type=str, required=True, help="Folder for extracted text (e.g. data/parsed/)")
    args = parser.parse_args()

    load_all_pdfs(args.input, args.output)