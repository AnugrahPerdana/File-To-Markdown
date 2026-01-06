from fastapi import FastAPI, File, UploadFile, Form
import pytesseract
from pdf2image import convert_from_bytes
from PIL import Image
import cv2
import numpy as np
from io import BytesIO
from pdfminer.high_level import extract_text
import fitz
import logging
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
from markitdown import MarkItDown
import jiwer
import tempfile
from dotenv import load_dotenv
from minio import Minio
from typing import Optional
import subprocess
from docx import Document
import json
import csv
import pandas as pd

app = FastAPI()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

POPPLER_PATH = os.getenv("POPPLER_PATH")
SOFFICE_PATH = os.getenv("SOFFICE_PATH")
executor = ThreadPoolExecutor(max_workers=4)

minio_client = Minio(
    endpoint=os.getenv("MINIO_ENDPOINT"),
    access_key=os.getenv("MINIO_ACCESS_KEY"),
    secret_key=os.getenv("MINIO_SECRET_KEY"),
    secure=True
)

def preprocess_image(image):
    img_cv = np.array(image)
    img_gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)
    _, img_bin = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    img_denoised = cv2.fastNlMeansDenoising(img_bin, h=30)
    return Image.fromarray(img_denoised)

def extract_text_from_image(image):
    processed_img = preprocess_image(image)
    return pytesseract.image_to_string(processed_img, config="--psm 3")

def extract_text_pdfminer(pdf_bytes):
    return extract_text(BytesIO(pdf_bytes)).strip()

def has_images(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    for page in doc:
        if page.get_images(full=True):
            return True
    return False

async def process_ocr_images(images):
    loop = asyncio.get_running_loop()
    tasks = [loop.run_in_executor(executor, extract_text_from_image, img) for img in images]
    ocr_results = await asyncio.gather(*tasks)
    return ocr_results

def convert_to_md(text: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(text.encode("utf-8"))
        temp_filepath = temp_file.name

    logger.info(f"Converting file: {temp_filepath}")
    markitdown = MarkItDown()
    result = markitdown.convert(temp_filepath)
    os.unlink(temp_filepath)

    return result.text_content

def normalize_text(text):
    import re
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9.,!?\'"()\-\n ]', '', text)
    text = re.sub(r'(?<!\w)\.(?!\w)', '', text)
    text = re.sub(r'\n{2,}', '\n', text)
    return text.strip()

def convert_pptx_to_pdf(pptx_path: str, output_dir: str) -> str:
    subprocess.run([
        SOFFICE_PATH,
        "--headless",
        "--convert-to", "pdf",
        "--outdir", output_dir,
        pptx_path
    ], check=True)

    pdf_filename = os.path.splitext(os.path.basename(pptx_path))[0] + ".pdf"
    return os.path.join(output_dir, pdf_filename)

def extract_text_from_docx(docx_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp_file:
        tmp_file.write(docx_bytes)
        tmp_filepath = tmp_file.name

    doc = Document(tmp_filepath)
    text = "\n".join([para.text for para in doc.paragraphs])
    os.unlink(tmp_filepath)
    return text.strip()

def convert_doc_to_docx(doc_bytes: bytes, tmp_dir: str) -> Optional[str]:
    doc_path = os.path.join(tmp_dir, "input.doc")
    with open(doc_path, "wb") as f:
        f.write(doc_bytes)

    try:
        subprocess.run([
            SOFFICE_PATH,
            "--headless",
            "--convert-to", "docx",
            "--outdir", tmp_dir,
            doc_path
        ], check=True)
        return os.path.join(tmp_dir, "input.docx")
    except subprocess.CalledProcessError:
        return None

def extract_text_from_txt(txt_bytes: bytes) -> str:
    return txt_bytes.decode("utf-8").strip()

def extract_text_from_json(json_bytes: bytes) -> str:
    try:
        data = json.loads(json_bytes.decode("utf-8"))
        return json.dumps(data, indent=2)
    except json.JSONDecodeError:
        return ""

def extract_text_from_csv(csv_bytes: bytes) -> str:
    text = ""
    try:
        reader = csv.reader(csv_bytes.decode("utf-8").splitlines(), delimiter='~')
        for row in reader:
            text += " ".join(row) + "\n"
    except Exception as e:
        logger.error(f"Gagal membaca CSV: {str(e)}")
    return text.strip()

def extract_text_from_xlsx(xlsx_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp_file:
        tmp_file.write(xlsx_bytes)
        tmp_filepath = tmp_file.name

    try:
        df = pd.read_excel(tmp_filepath, sheet_name=None)
        content = ""
        for sheet_name, sheet_df in df.items():
            content += f"== Sheet: {sheet_name} ==\n"
            content += sheet_df.to_csv(index=False) + "\n"
        return content.strip()
    finally:
        os.unlink(tmp_filepath)

@app.post("/process_file/")
async def process_file(
    file: Optional[UploadFile] = File(None),
    bucket_name: Optional[str] = Form(None),
    file_name: Optional[str] = Form(None)
):
    content = None
    pdf_bytes = None
    extracted_text = ""

    if bucket_name and file_name:
        logger.info(f"Mengambil file {file_name} dari bucket {bucket_name}")
        try:
            response = minio_client.get_object(bucket_name, file_name)
            content = response.read()
            response.close()
            response.release_conn()
            logger.info(f"Berhasil ambil file {file_name} dari MinIO")
            filename = file_name
        except Exception as e:
            logger.error(f"Gagal ambil file dari MinIO: {e}")
            return {"error": "Gagal mengambil file dari MinIO"}
    elif file:
        content = await file.read()
        logger.info(f"Processing file: {file.filename}")
        filename = file.filename
    else:
        return {"error": "File tidak diberikan, baik melalui upload atau MinIO"}

    with tempfile.TemporaryDirectory() as tmp_dir:
        if filename.lower().endswith(".docx"):
            logger.info("Mendeteksi file DOCX, melakukan ekstraksi teks...")
            extracted_text = extract_text_from_docx(content)
        elif filename.lower().endswith(".doc"):
            logger.info("Mendeteksi file DOC, konversi ke DOCX...")
            converted_path = convert_doc_to_docx(content, tmp_dir)
            if converted_path and os.path.exists(converted_path):
                with open(converted_path, "rb") as f:
                    docx_bytes = f.read()
                extracted_text = extract_text_from_docx(docx_bytes)
            else:
                return {"error": "Gagal mengonversi DOC ke DOCX"}
        elif filename.lower().endswith(".txt"):
            logger.info("Mendeteksi file TXT...")
            extracted_text = extract_text_from_txt(content)
        elif filename.lower().endswith(".json"):
            logger.info("Mendeteksi file JSON...")
            extracted_text = extract_text_from_json(content)
        elif filename.lower().endswith(".csv"):
            logger.info("Mendeteksi file CSV...")
            extracted_text = extract_text_from_csv(content)
        elif filename.lower().endswith(".xlsx"):
            logger.info("Mendeteksi file XLSX...")
            extracted_text = extract_text_from_xlsx(content)
        elif filename.lower().endswith((".jpg", ".jpeg", ".png")):
            logger.info("Mendeteksi file gambar (JPG/PNG), melakukan OCR...")
            try:
                image = Image.open(BytesIO(content))
                extracted_text = extract_text_from_image(image)
            except Exception as e:
                logger.error(f"Gagal melakukan OCR pada gambar: {str(e)}")
                return {"error": "Gagal mengekstrak teks dari gambar"}
        elif filename.lower().endswith(".pptx"):
            pptx_path = os.path.join(tmp_dir, filename)
            with open(pptx_path, "wb") as f:
                f.write(content)
            try:
                pdf_path = convert_pptx_to_pdf(pptx_path, tmp_dir)
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                logger.info("PPTX berhasil dikonversi ke PDF")
            except subprocess.CalledProcessError as e:
                logger.error(f"Konversi PPTX ke PDF gagal: {str(e)}")
                return {"error": "Konversi PPTX ke PDF gagal"}
        else:
            pdf_bytes = content

    if pdf_bytes and filename.lower().endswith(".pdf"):
        extracted_text = extract_text_pdfminer(pdf_bytes)

        if has_images(pdf_bytes):
            logger.info("PDF mengandung gambar, melakukan OCR...")
            images = convert_from_bytes(pdf_bytes, poppler_path=POPPLER_PATH, dpi=75)
            ocr_results = await process_ocr_images(images)

            for idx, text in enumerate(ocr_results):
                if text.strip():
                    extracted_text += f"\n== Halaman {idx + 1} (OCR) ==\n{text}\n"

    if not extracted_text.strip():
        return {"error": "Tidak ada teks yang bisa diekstraksi dari file."}

    markdown_text = convert_to_md(extracted_text)

    normalized_ref = normalize_text(extracted_text)
    normalized_ext = normalize_text(markdown_text)
    wer = jiwer.wer(normalized_ref, normalized_ext)
    logger.info(f"WER: {wer:.4f}")

    return {
        "markdown": markdown_text,
        "word_error_rate": wer
    }
