# IntelliExtract AI

**Intelligent Text Extraction and Multimodal Retrieval using OCR and CLIP**: *Extract. Understand. Discover.*

IntelliExtract AI is a single-file Python project that reads text from scanned documents and images, and understands what the document *looks like*. It combines:

- **OpenCV** to clean up the image,
- **Tesseract OCR** to extract the text, word positions and confidence scores,
- **CLIP** (`openai/clip-vit-base-patch32`) to compare the image with text descriptions.

It runs in **one Google Colab cell**. No setup, GPU or paid API is needed.

---

## Features

| Stage | What it does |
|---|---|
| Image preprocessing (OpenCV) | Grayscale, resize to OCR-friendly resolution, noise removal (only when the image is noisy), CLAHE contrast enhancement, automatic deskew, adaptive thresholding |
| Text extraction (Tesseract) | Text with original line and paragraph breaks, per-word confidence, average confidence, low-confidence words flagged |
| Best-input selection | OCR runs on both the binarised and the contrast-enhanced image, and the better reading is kept |
| Information extraction | Emails, URLs, phone numbers, dates, amounts and percentages found in the text |
| Text detection view | Word bounding boxes coloured by confidence (green = high, orange = medium, red = low) |
| CLIP image encoding | 512-dimensional normalised image embedding |
| Document type (zero-shot) | CLIP ranks the image against 11 document types (invoice, receipt, form, letter, report, certificate, ID card, handwritten note, table, chart, photo) |
| Semantic search | Your query is compared with the image (CLIP cosine similarity) and with the extracted text (keyword match), giving a combined relevance score and an explanation |
| Report and export | Summary table, visualisations, `extracted_text.txt` and `intelliextract_report.json` |

Input formats: **PNG, JPG/JPEG, TIFF, BMP, WEBP and PDF** (one page is analysed; `PDF_PAGE` chooses which).

## How it works

```
Image / PDF
   │
   ▼
OpenCV preprocessing ──► Tesseract OCR ──► text + word boxes + confidence ──► entity extraction
   │                                                │
   ▼                                                ▼
CLIP image embedding ──► zero-shot document type    keyword match with query
   │                                                │
   └──────────► CLIP similarity with query ◄────────┘
                          │
                          ▼
           combined relevance + report + downloads
```

## Run in Google Colab (recommended)

1. Open https://colab.research.google.com and create a **New notebook**.
2. Copy the full contents of [`intelliextract_ai.py`](intelliextract_ai.py) into **one cell**.
3. Run the cell (▶ or `Shift + Enter`). It will:
   - install Tesseract and any missing Python libraries,
   - load the CLIP model (about 600 MB, downloaded on first run),
   - ask you to **upload** an image or PDF,
   - ask for a **search query**, e.g. `invoice`, `receipt with total`, `handwritten note`.
4. The results appear below the cell, and two files download automatically.

A GPU runtime (*Runtime → Change runtime type → T4 GPU*) makes CLIP faster but is optional.

## Run locally (optional)

Requirements: Python 3.10+ and Tesseract OCR installed.
- Windows: https://github.com/UB-Mannheim/tesseract/wiki
- macOS: `brew install tesseract`
- Linux: `sudo apt-get install tesseract-ocr`

```bash
python intelliextract_ai.py path/to/document.jpg "invoice with amount due"
```

The script installs missing Python packages itself. When run locally, the charts are saved as PNG files instead of being displayed.

## Output

The script prints and displays:

1. **OCR extraction results**: the extracted text, average confidence, word count and low-confidence words.
2. **Extracted information**: emails, phone numbers, dates, amounts and so on.
3. **Document type**: the top CLIP zero-shot predictions.
4. **Multimodal analysis**: the query, CLIP cosine similarity, matched query terms, combined relevance and an explanation.
5. **Visualisation**: original image, preprocessed image, OCR boxes, and a document-type chart.
6. **Final report**: a summary table of every stage with timings.

Files created:

| File | Content |
|---|---|
| `extracted_text.txt` | Extracted text (downloaded in Colab) |
| `intelliextract_report.json` | Full results: preprocessing steps, OCR stats, entities, CLIP scores, timings (downloaded in Colab) |
| `intelliextract_result.png` | Original / preprocessed / OCR-boxes figure |
| `intelliextract_document_type.png` | Document-type score chart |

## Settings

These are at the top of the script, after the imports:

| Setting | Default | Meaning |
|---|---|---|
| `CLIP_MODEL_NAME` | `openai/clip-vit-base-patch32` | Hugging Face CLIP model |
| `OCR_LANGUAGE` | `eng` | Tesseract language(s), e.g. `eng+hin` (install the language pack first) |
| `OCR_PSM` | `3` | Tesseract page segmentation mode: `3` = automatic layout, `6` = single block of text |
| `LOW_CONFIDENCE` | `60` | Words below this confidence are flagged |
| `PDF_PAGE` | `1` | Page of a PDF to analyse |
| `DOCUMENT_TYPES` | 11 types | Labels and descriptions used for zero-shot classification; add your own |
| `CLIP_LOW`, `CLIP_HIGH` | `0.18`, `0.32` | Range used to map raw CLIP cosine values to a 0–1 relevance scale |

## Technologies

Python · OpenCV · Tesseract OCR (pytesseract) · PyTorch · Hugging Face Transformers (CLIP) · PyMuPDF · NumPy · Pillow · Matplotlib · Google Colab

## Limitations

- **CLIP does not read text.** It compares the overall look of the image with a description; reading text is Tesseract's job.
- **Scores are not probabilities of correctness.**
  - CLIP cosine similarity (typically 0.15–0.35 for image vs text) is a ranking signal.
  - The document-type scores are relative across the listed candidate types only.
  - OCR confidence is Tesseract's own estimate.
- **OCR quality depends on the input.** Handwriting, very low-resolution or blurred photos, complex tables and decorative fonts may give errors.
- **One image (or one PDF page) is analysed per run.**
