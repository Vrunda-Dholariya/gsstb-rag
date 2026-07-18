"""
ingest.py - Turn textbook PDFs into small, searchable chunks with metadata.

Every chunk remembers WHERE it came from (book, standard, subject, page)
That metadata will make accuracte citations possible.

"""

import os
import re
from pypdf import PdfReader

def decode_glyphs(text):
    """Some GSSTB PDFs use broken fonts that extract as glyph names like '/G101'
    instead of real letters. The number IS the character code:
        /G101 -> chr(101) -> 'e'
        /G32 -> chr(32) -> ' ' (space)
    This converts those codes back into readable text.
    """
    def replace(match):
        code = int(match.group(1))
        if 0 <= code <= 0x10FFFF:
            return chr(code)
        return ""
    return re.sub(r"/G(\d+)", replace, text)

def parse_filename(filename):
    """Extract standard and subject from a name like Std9_Science.pdf."""
    name = os.path.splitext(filename)[0]
    match = re.match(r"Std(\d+)_(.+)", name)

    if match:
        standard = match.group(1)
        subject = match.group(2).replace("_", " ")
    else:
        standard = "Unknown"
        subject = name
    return standard, subject


def load_pdf(pdf_path):
    """Read one PDF and return a list of pages, each with text + metadata"""
    filename = os.path.basename(pdf_path)
    standard, subject = parse_filename(filename)

    reader = PdfReader(pdf_path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = decode_glyphs(text)
        text = text.strip()

        if not text:
            continue
        pages.append({
            "text": text,
            "source": filename,
            "standard": standard,
            "subject": subject,
            "page": page_number,
        })
    return pages


def chunk_text(text, chunk_size=1000, overlap=200):
    """Split a long text into overlapping chunks of chunk_size characters"""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(text), step):
        chunk=text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)

    return chunks

def chunk_pages(pages, chunk_size=1000, overlap=200):
    """Turn page dicts into chunk dicts, carrying metadata along."""
    all_chunks=[]
    for pages in pages:
        for chunk in chunk_text(pages["text"], chunk_size, overlap):
            all_chunks.append({
                "text": chunk,
                "source": pages["source"],
                "standard": pages["standard"],
                "subject": pages["subject"],
                "page": pages["page"],
            })

    return all_chunks

def load_all_pdfs(pdf_folder, chunk_size=1000, overlap=200):
    """Load and chunk every PDF in a folder"""
    all_chunks=[]

    for filename in sorted(os.listdir(pdf_folder)):
        if not filename.lower().endswith(".pdf"):
            continue
        pdf_path = os.path.join(pdf_folder, filename)
        print(f"Reading {filename} ...")

        pages=load_pdf(pdf_path)
        chunks = chunk_pages(pages, chunk_size, overlap)

        print(f" ->{len(pages)} pages, {len(chunks)} chunks")
        all_chunks.extend(chunks)
    return all_chunks

if __name__ == "__main__":
    chunks=load_all_pdfs("data/pdfs")

    print(f"\n TOTAL CHUNKS: {len(chunks)}")
    print("\nExample chunk:")
    print(chunks[10])

