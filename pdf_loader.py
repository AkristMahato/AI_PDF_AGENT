import pdfplumber

def extract_pdf_text(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        extracted_text = "\n\n".join(
            page.extract_text() or "" 
            for page in pdf.pages
        )
    return extracted_text