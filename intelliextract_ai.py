# 1. INSTALL DEPENDENCIES
import importlib.util
import os
import shutil
import subprocess
import sys

try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
IN_NOTEBOOK = "ipykernel" in sys.modules

print("Installing required libraries...")

if shutil.which("tesseract") is None:
    if sys.platform.startswith("linux") and shutil.which("apt-get"):
        install = ["apt-get", "install", "-y", "-qq", "tesseract-ocr"]
        if subprocess.run(install, capture_output=True).returncode != 0:
            subprocess.run(["apt-get", "update", "-qq"], check=True, capture_output=True)
            subprocess.run(install, check=True, capture_output=True)
    else:
        raise SystemExit(
            "Tesseract OCR is not installed. Install it from "
            "https://github.com/UB-Mannheim/tesseract/wiki (Windows), `brew install tesseract` (macOS) "
            "or `sudo apt-get install tesseract-ocr` (Linux), then run again."
        )

REQUIRED = {
    "pytesseract": "pytesseract",
    "cv2": "opencv-python-headless",
    "transformers": "transformers",
    "torch": "torch",
    "PIL": "pillow",
    "matplotlib": "matplotlib",
    "fitz": "pymupdf",
}
missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

# 2. IMPORT LIBRARIES
import json
import re
import time

import cv2
import fitz
import matplotlib

if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytesseract
import torch
from PIL import Image
from pytesseract import Output
from transformers import CLIPModel, CLIPProcessor

try:
    from IPython.display import Markdown, display
except ImportError:
    Markdown = None

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
OCR_LANGUAGE = "eng"
OCR_PSM = 3
LOW_CONFIDENCE = 60
PDF_PAGE = 1
DOCUMENT_TYPES = {
    "Invoice": "a scanned invoice with item prices and a total amount",
    "Receipt": "a printed shop receipt",
    "Form": "a printed form with fields to fill in",
    "Letter": "a printed letter",
    "Report / article": "a printed page with paragraphs of text",
    "Certificate": "a certificate or diploma",
    "ID card": "an identity card with a photo",
    "Handwritten note": "a handwritten note",
    "Table / spreadsheet": "a table or spreadsheet with rows and columns",
    "Chart / graph": "a chart or graph",
    "Photo (no document)": "a photograph of a scene with no document",
}
CLIP_LOW, CLIP_HIGH = 0.18, 0.32

timings = {}

# 3. DEVICE CONFIGURATION
device = "cuda" if torch.cuda.is_available() else "cpu"
print("\nDevice:", device)

# 4. LOAD CLIP MODEL
print("\nLoading CLIP model...")
t0 = time.perf_counter()
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
clip_model.eval()
timings["clip_load_s"] = round(time.perf_counter() - t0, 2)
print("CLIP model loaded successfully!")

def _features(out):
    if not torch.is_tensor(out):
        out = out.pooler_output
    return out / out.norm(dim=-1, keepdim=True)

def clip_image_embedding(pil_img):
    inputs = processor(images=pil_img.convert("RGB"), return_tensors="pt").to(device)
    with torch.inference_mode():
        return _features(clip_model.get_image_features(pixel_values=inputs["pixel_values"]))

def clip_text_embeddings(texts):
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.inference_mode():
        return _features(clip_model.get_text_features(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]))

# 5. UPLOAD IMAGE
def load_input():
    if IN_COLAB:
        from google.colab import files
        print("\nUpload an image or scanned document (PNG, JPG, TIFF, BMP, WEBP or PDF):")
        uploaded = files.upload()
        if not uploaded:
            raise ValueError("No image uploaded.")
        name = next(iter(uploaded))
        return name, uploaded[name]
    if not IN_NOTEBOOK and len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = input("\nPath to an image or PDF: ").strip().strip('"')
    with open(path, "rb") as f:
        return os.path.basename(path), f.read()

filename, raw = load_input()

if raw[:5] == b"%PDF-":
    pdf = fitz.open(stream=raw, filetype="pdf")
    page_index = min(max(PDF_PAGE, 1), pdf.page_count) - 1
    pix = pdf[page_index].get_pixmap(dpi=200)
    image = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3],
                         cv2.COLOR_RGB2BGR)
    print(f"PDF with {pdf.page_count} page(s): analysing page {page_index + 1}.")
    pdf.close()
else:
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

if image is None:
    raise ValueError("Unable to read image. Upload a valid image or PDF file.")

original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
print(f"Loaded {filename}: {image.shape[1]} x {image.shape[0]} px")

# 6. IMAGE PREPROCESSING USING OPENCV
print("\nPerforming image preprocessing...")
t0 = time.perf_counter()
steps = []

def rotate_keep_size(img, angle, border):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=border)

def estimate_skew(gray_img):
    scale = min(1.0, 1000 / max(gray_img.shape))
    small = cv2.resize(gray_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if ink.mean() < 1:
        return 0.0
    h, w = ink.shape

    def score(a):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        return np.var(cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST).sum(axis=1, dtype=np.float64))

    coarse = max(np.arange(-10, 10.01, 1.0), key=score)
    return float(max(np.arange(coarse - 1, coarse + 1.01, 0.1), key=score))

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
geometry = original.copy()
steps.append("Grayscale conversion")

longest = max(gray.shape)
if longest < 1600 or longest > 3500:
    factor = (2000 / longest) if longest < 1600 else (3500 / longest)
    factor = min(factor, 2.5)
    interp = cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA
    gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=interp)
    geometry = cv2.resize(geometry, None, fx=factor, fy=factor, interpolation=interp)
    steps.append(f"Resize x{factor:.2f}")

noise = float(np.std(gray.astype(np.int16) - cv2.medianBlur(gray, 3).astype(np.int16)))
if noise > 4:
    gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    steps.append(f"Non-local means denoising (noise level {noise:.1f})")

enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
steps.append("CLAHE contrast enhancement")

skew = estimate_skew(enhanced)
if abs(skew) >= 0.3:
    enhanced = rotate_keep_size(enhanced, skew, 255)
    geometry = rotate_keep_size(geometry, skew, (255, 255, 255))
    steps.append(f"Deskew ({skew:+.1f} deg)")

processed = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)
steps.append("Adaptive Gaussian thresholding")
timings["preprocessing_s"] = round(time.perf_counter() - t0, 2)
for s in steps:
    print("  -", s)

# 7. OCR TEXT EXTRACTION
print("\nExtracting text using Tesseract OCR...")
t0 = time.perf_counter()

def run_tesseract(img):
    data = pytesseract.image_to_data(img, lang=OCR_LANGUAGE, config=f"--oem 1 --psm {OCR_PSM}",
                                     output_type=Output.DICT)
    words = []
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            continue
        if word and conf >= 0:
            words.append({"text": word, "conf": conf,
                          "box": (data["left"][i], data["top"][i], data["width"][i], data["height"][i]),
                          "line": (data["block_num"][i], data["par_num"][i], data["line_num"][i])})
    return words

candidates = {"binarised": run_tesseract(processed), "contrast-enhanced": run_tesseract(enhanced)}
ocr_source = max(candidates, key=lambda k: (sum(w["conf"] >= LOW_CONFIDENCE for w in candidates[k]),
                                            np.mean([w["conf"] for w in candidates[k]]) if candidates[k] else 0))
ocr_words = candidates[ocr_source]

lines, current, last_key = [], [], None
for w in ocr_words:
    if last_key is not None and w["line"] != last_key:
        lines.append(" ".join(current))
        if w["line"][:2] != last_key[:2]:
            lines.append("")
        current = []
    current.append(w["text"])
    last_key = w["line"]
if current:
    lines.append(" ".join(current))
extracted_text = "\n".join(lines).strip()
extracted_words = [w["text"] for w in ocr_words]
confidences = [w["conf"] for w in ocr_words]
avg_confidence = float(np.mean(confidences)) if confidences else 0.0
low_conf_words = [w["text"] for w in ocr_words if w["conf"] < LOW_CONFIDENCE]
timings["ocr_s"] = round(time.perf_counter() - t0, 2)

# 8. DISPLAY OCR RESULTS
print("\n" + "=" * 55)
print("OCR EXTRACTION RESULTS")
print("=" * 55)
print(extracted_text if extracted_text else "No readable text detected.")
print("\nAverage OCR confidence:", round(avg_confidence, 2), "%")
print("Words detected:", len(extracted_words), f"| OCR input: {ocr_source} image")
if low_conf_words:
    print(f"Low-confidence words (< {LOW_CONFIDENCE}):", ", ".join(low_conf_words[:25]))

PATTERNS = {
    "Emails": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "URLs": r"https?://\S+|www\.\S+",
    "Phone numbers": r"\+?\d[\d\s().-]{7,}\d",
    "Dates": r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}\b",
    "Amounts": r"(?:[$€£₹]|Rs\.?|INR|USD|EUR)\s?\d[\d,]*(?:\.\d{1,2})?|\b\d[\d,]*\.\d{2}\b",
    "Percentages": r"\b\d+(?:\.\d+)?\s?%",
}
entities = {}
for label, pattern in PATTERNS.items():
    found = []
    for m in re.findall(pattern, extracted_text, flags=re.IGNORECASE):
        m = m.strip().rstrip(".,;")
        if label == "Phone numbers" and not 9 <= sum(c.isdigit() for c in m) <= 15:
            continue
        if label == "Phone numbers" and re.fullmatch(PATTERNS["Dates"], m):
            continue
        if m not in found:
            found.append(m)
    if found:
        entities[label] = found
if entities:
    print("\nExtracted information:")
    for label, values in entities.items():
        print(f"  {label}: {', '.join(values[:10])}")

# 9. DRAW TEXT BOUNDING BOXES
boxed = geometry.copy()
for w in ocr_words:
    x, y, bw, bh = w["box"]
    color = (0, 170, 60) if w["conf"] >= 85 else (255, 150, 0) if w["conf"] >= LOW_CONFIDENCE else (230, 30, 30)
    cv2.rectangle(boxed, (x, y), (x + bw, y + bh), color, 2)

# 10. CLIP IMAGE EMBEDDING
print("\nGenerating CLIP image embeddings...")
t0 = time.perf_counter()
pil_image = Image.fromarray(original)
image_features = clip_image_embedding(pil_image)

type_features = clip_text_embeddings(list(DOCUMENT_TYPES.values()))
type_logits = (100.0 * image_features @ type_features.T).squeeze(0)
type_scores = type_logits.softmax(dim=-1).cpu().numpy()
type_ranking = sorted(zip(DOCUMENT_TYPES, type_scores), key=lambda t: -t[1])
document_type = type_ranking[0][0]
timings["clip_s"] = round(time.perf_counter() - t0, 2)
print("Embedding size:", image_features.shape[-1])
print("Predicted document type (CLIP zero-shot):", document_type)
for label, score in type_ranking[:3]:
    print(f"  {label:<22} {score:.3f}")

# 11. CLIP TEXT EMBEDDING AND SEMANTIC MATCHING
print("\nEnter semantic search descriptions.")
if not IN_NOTEBOOK and len(sys.argv) > 2:
    query = sys.argv[2].strip()
else:
    try:
        query = input("Enter your search query (e.g. invoice, handwritten note, receipt): ").strip()
    except EOFError:
        query = ""
if not query:
    query = "a scanned document containing text"

text_features = clip_text_embeddings([query])
similarity = (image_features @ text_features.T).item()
clip_relevance = min(1.0, max(0.0, (similarity - CLIP_LOW) / (CLIP_HIGH - CLIP_LOW)))

STOPWORDS = {"a", "an", "the", "of", "and", "or", "for", "to", "in", "on", "with", "is", "are", "this", "that",
             "find", "show", "search", "document", "documents", "image", "images", "page", "pages", "containing",
             "contains", "about", "related", "me", "all", "any", "some", "scanned", "text"}

def norm_word(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word

query_terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOPWORDS]
ocr_vocab = {norm_word(t) for t in re.findall(r"[a-z0-9]+", extracted_text.lower())}
matched_terms = [t for t in query_terms if norm_word(t) in ocr_vocab]
keyword_relevance = len(matched_terms) / len(query_terms) if query_terms else 0.0
exact_match = bool(extracted_text) and query.lower() in extracted_text.lower()
combined_relevance = 0.5 * keyword_relevance + 0.5 * clip_relevance if query_terms else clip_relevance

# 12. OCR + CLIP COMBINED ANALYSIS
print("\n" + "=" * 55)
print("MULTIMODAL ANALYSIS")
print("=" * 55)
print("Search query:", query)
print("CLIP cosine similarity:", round(similarity, 4), f"(relevance {clip_relevance:.2f} on a 0-1 scale)")
print("OCR words detected:", len(extracted_words))
print("Exact OCR query match:", exact_match)
print("Query terms found in OCR text:", f"{matched_terms or 'none'} of {query_terms or '[]'}")
print("Combined relevance (OCR keywords + CLIP):", round(combined_relevance, 3))
reasons = []
if matched_terms:
    reasons.append(f"the extracted text contains {', '.join(repr(t) for t in matched_terms)}")
reasons.append(f"the image has {'high' if clip_relevance >= 0.66 else 'moderate' if clip_relevance >= 0.33 else 'low'} "
               f"visual similarity to the query")
print("Explanation:", "; ".join(reasons) + ".")
print("\nNote: CLIP similarity is not an OCR accuracy score.")

# 13. VISUALIZATION
fig = plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plt.imshow(original)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(processed, cmap="gray")
plt.title("OpenCV Preprocessed Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(boxed)
plt.title(f"OCR Text Detection ({len(extracted_words)} words, avg conf {avg_confidence:.1f}%)")
plt.axis("off")
plt.tight_layout()
fig.savefig("intelliextract_result.png", dpi=110, bbox_inches="tight")
plt.show()

fig2, ax = plt.subplots(figsize=(8, 4))
labels = [t[0] for t in type_ranking][::-1]
scores = [float(t[1]) for t in type_ranking][::-1]
ax.barh(labels, scores, color="#3b6ff5", height=0.6)
ax.set_xlabel("CLIP zero-shot score (relative across these candidate types)")
ax.set_title("Document type")
ax.set_xlim(0, 1)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
plt.tight_layout()
fig2.savefig("intelliextract_document_type.png", dpi=110, bbox_inches="tight")
plt.show()

# 14. FINAL OUTPUT
entity_summary = "; ".join(f"{k}: {len(v)}" for k, v in entities.items()) or "none found"
report_md = f"""
## INTELLIEXTRACT AI - FINAL REPORT

**Processing completed successfully** for `{filename}`.

| Component | Result |
|---|---|
| Image preprocessing | {len(steps)} steps: {", ".join(steps)} ({timings['preprocessing_s']} s) |
| OCR extraction | {len(extracted_words)} words, average confidence {avg_confidence:.1f}%, {len(low_conf_words)} low-confidence ({timings['ocr_s']} s) |
| Extracted information | {entity_summary} |
| CLIP image encoding | {image_features.shape[-1]}-dim embedding ({CLIP_MODEL_NAME}, {device}) |
| Document type (zero-shot) | {document_type} ({type_ranking[0][1]:.2f}) |
| CLIP text encoding | query: "{query}" |
| Semantic comparison | cosine {similarity:.4f}, combined relevance {combined_relevance:.3f} |
"""
if IN_NOTEBOOK and Markdown is not None:
    display(Markdown(report_md))
else:
    print(report_md)

print("\nEXTRACTED TEXT:\n")
print(extracted_text if extracted_text else "No text detected.")
print("\nCLIP SIMILARITY:", round(similarity, 4))

# 15. SAVE OCR OUTPUT
output_file = "extracted_text.txt"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(extracted_text)

report_file = "intelliextract_report.json"
with open(report_file, "w", encoding="utf-8") as f:
    json.dump({
        "file": filename,
        "preprocessing_steps": steps,
        "ocr": {"text": extracted_text, "words": len(extracted_words),
                "average_confidence": round(avg_confidence, 2), "low_confidence_words": low_conf_words,
                "ocr_input": ocr_source, "language": OCR_LANGUAGE, "psm": OCR_PSM},
        "entities": entities,
        "clip": {"model": CLIP_MODEL_NAME, "document_type": document_type,
                 "document_type_scores": {k: round(float(v), 4) for k, v in type_ranking},
                 "query": query, "cosine_similarity": round(similarity, 4),
                 "clip_relevance": round(clip_relevance, 4)},
        "query_terms_matched": matched_terms,
        "combined_relevance": round(combined_relevance, 4),
        "timings_s": timings,
    }, f, indent=2, ensure_ascii=False)

if IN_COLAB:
    from google.colab import files
    print("\nDownloading extracted text...")
    files.download(output_file)
    files.download(report_file)
else:
    print(f"\nSaved: {output_file}, {report_file}, intelliextract_result.png, intelliextract_document_type.png")

print("\nINTELLIEXTRACT AI EXECUTION FINISHED!")
