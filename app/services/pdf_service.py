import os
import tempfile
import pdfplumber
import httpx
import shutil
import opendataloader_pdf
import shutil
from fastapi import UploadFile


async def download_file(url: str) -> str:
    """
    Download remote PDF into a temporary local file and return its path.
    """
    suffix = ".pdf"
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_path = temp_file.name
    temp_file.close()

    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "").lower()
        if "pdf" not in content_type and not url.lower().endswith(".pdf"):
            os.unlink(temp_path)
            raise ValueError("The provided URL does not appear to be a PDF file.")

        with open(temp_path, "wb") as f:
            f.write(response.content)

    return temp_path


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text page by page from a local PDF file.
    """
    text_parts = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

    return "\n".join(text_parts)


def extract_text_from_pdf_v2(pdf_path: str) -> str:
    """
    Extract text using opendataloader-pdf.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        opendataloader_pdf.convert(
            input_path=[pdf_path],
            output_dir=temp_dir,
            format="text"
        )

        all_text = []
        for root, _, files in os.walk(temp_dir):
            for file in files:
                if file.endswith('.md') or file.endswith('.txt'):
                    with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                        all_text.append(f.read())
        return "\n\n".join(all_text)



def save_upload_file(file: UploadFile) -> str:
    """Save an UploadFile wrapper context to a local temporary file."""
    suffix = ".pdf"
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_path = temp_file.name
    temp_file.close()

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return temp_path
