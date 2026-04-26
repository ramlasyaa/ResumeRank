"""
extract_text.py
---------------
Reads text from different file formats:
    - PDF  (.pdf)   → using PyPDF2
    - Word (.docx)  → using python-docx
    - Text (.txt)   → plain read

This is the first step — before we can do any NLP,
we need the raw text from each resume file.
"""

import os
import PyPDF2
import docx


def extract_from_pdf(file_path):
    """
    Extract all text from a PDF file.
    Loops through every page and joins the text.
    """
    text = ""
    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " "
    except Exception as e:
        print(f"  [Warning] Could not read PDF {file_path}: {e}")
    return text.strip()


def extract_from_docx(file_path):
    """
    Extract all paragraphs from a Word document.
    """
    text = ""
    try:
        doc = docx.Document(file_path)
        for para in doc.paragraphs:
            text += para.text + " "
    except Exception as e:
        print(f"  [Warning] Could not read DOCX {file_path}: {e}")
    return text.strip()


def extract_from_txt(file_path):
    """Read a plain .txt file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception as e:
        print(f"  [Warning] Could not read TXT {file_path}: {e}")
        return ""


def extract_text(file_path):
    """
    Detect file type and extract text accordingly.
    Returns the raw text as a string.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return extract_from_pdf(file_path)
    elif ext == ".docx":
        return extract_from_docx(file_path)
    elif ext == ".txt":
        return extract_from_txt(file_path)
    else:
        print(f"  [Skipping] Unsupported file type: {file_path}")
        return ""


def load_all_resumes(folder):
    """
    Load all resumes from a folder.

    Returns:
        dict: { filename: extracted_text }
    """
    resumes = {}
    supported = (".pdf", ".docx", ".txt")

    files = [
        f for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in supported
    ]

    if not files:
        print(f"\n[ERROR] No resume files found in: {folder}")
        print("  Add .pdf, .docx, or .txt files to the resumes/ folder.")
        return {}

    print(f"\n📄 Loading {len(files)} resumes from: {folder}")

    for filename in files:
        path = os.path.join(folder, filename)
        text = extract_text(path)

        if text:
            resumes[filename] = text
            print(f"  ✅ {filename}  ({len(text.split())} words)")
        else:
            print(f"  ⚠️  {filename}  (empty or unreadable)")

    return resumes
