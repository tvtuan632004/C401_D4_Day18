"""Extract text from PDF files in data/ and convert to Markdown."""
import sys
try:
    import fitz  # pymupdf
except ImportError:
    print("Installing pymupdf...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pymupdf", "-q"])
    import fitz

import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def extract_pdf_to_md(pdf_path: str, max_pages: int = 30) -> str:
    """Extract text from PDF and format as Markdown."""
    doc = fitz.open(pdf_path)
    text_parts = []
    basename = os.path.basename(pdf_path).replace(".pdf", "")
    text_parts.append(f"# {basename}\n")
    
    for i, page in enumerate(doc):
        if i >= max_pages:
            break
        text = page.get_text("text")
        if text.strip():
            text_parts.append(f"\n## Trang {i+1}\n")
            text_parts.append(text.strip())
    
    doc.close()
    return "\n\n".join(text_parts)


if __name__ == "__main__":
    pdfs = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
    print(f"Found {len(pdfs)} PDF files in {DATA_DIR}")
    
    for i, pdf_file in enumerate(sorted(pdfs), 1):
        pdf_path = os.path.join(DATA_DIR, pdf_file)
        print(f"\n[{i}] Extracting: {pdf_file}")
        
        md_text = extract_pdf_to_md(pdf_path, max_pages=20)
        
        md_filename = f"sample_{i:02d}.md"
        md_path = os.path.join(DATA_DIR, md_filename)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        
        print(f"    -> Saved: {md_filename} ({len(md_text)} chars)")
    
    print("\nDone!")
