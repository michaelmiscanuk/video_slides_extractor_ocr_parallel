"""
Video Slides Extractor (Multi-Core CPU Optimized)
Extracts slides from video files using all CPU threads for maximum performance.

Usage:
    1. Place your video file in this folder (any format: .mp4, .avi, .mkv, .mov, etc.)
    2. Update VIDEO_FILE config below with your filename
    3. Run: python extract_slides_cpu.py
    4. Get slides.pdf in the same folder
"""

# pylint: disable=no-member

import os
import sys
import tempfile
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import Manager
import multiprocessing

import cv2
import numpy as np
from PIL import Image
import pytesseract
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from PyPDF2 import PdfWriter, PdfReader

# ==================== CONFIGURATION ====================
VIDEO_FILE = "video.mp4"  # Video filename (place in same folder as script)
OUTPUT_NAME = "slides"  # Output name (creates slides.pdf and slides.pptx)
SKIP_SECONDS = 2  # Check every N seconds (lower = more thorough but slower)
DIFF_THRESHOLD = 30  # Slide change sensitivity (lower = more sensitive, 15-50 typical)
MIN_SLIDE_DURATION = 1.0  # Minimum seconds a slide must be displayed
TRANSITION_SKIP = (
    0.5  # Seconds to skip after detecting change (avoids transition artifacts)
)
MAX_WORKERS = os.cpu_count() or 8  # Automatically use all available CPU threads
# =======================================================

# Script directory paths
SCRIPT_DIR = Path(__file__).parent.resolve()
VIDEO_PATH = SCRIPT_DIR / VIDEO_FILE
OUTPUT_PDF = SCRIPT_DIR / f"{OUTPUT_NAME}.pdf"


def check_dependencies():
    """Check and install required packages automatically."""
    required = {
        "cv2": "opencv-python",
        "PIL": "Pillow",
        "numpy": "numpy",
        "pytesseract": "pytesseract",
        "reportlab": "reportlab",
        "PyPDF2": "PyPDF2",
    }

    missing = []
    for module, package in required.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)

    if missing:
        print(f"Installing missing packages: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
        print("Dependencies installed. Please re-run the script.")
        sys.exit(0)

    # Info about performance
    print(f"⚡ Using {MAX_WORKERS} CPU processes for maximum performance")
    print(f"🔥 Multiprocessing enabled to bypass Python GIL limitations")

    # Check for Tesseract OCR (REQUIRED)
    try:
        pytesseract.get_tesseract_version()
        print("✓ Tesseract OCR detected - PDF will have selectable text")
    except Exception:
        print("\n❌ ERROR: Tesseract OCR not found!")
        print("\nTesseract is REQUIRED for creating searchable PDFs.")
        print("\nInstall Tesseract OCR:")
        print("  Windows: https://github.com/UB-Mannheim/tesseract/wiki")
        print("  Or via Chocolatey: choco install tesseract")
        print("  Or via Scoop: scoop install tesseract")
        print("\nAfter installation, restart your terminal and re-run the script.")
        sys.exit(1)


def extract_frames_optimized(video_path: Path, skip_seconds: float) -> list:
    """Extract high-quality frames from video at regular intervals."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    frame_interval = int(fps * skip_seconds)

    # Set high quality decoding
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for better quality

    print(f"Video: {duration:.1f}s, {fps:.1f} FPS, {total_frames} frames")
    print(
        f"Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
    )

    # Pre-calculate frame indices
    frame_indices = list(range(0, total_frames, frame_interval))
    frames = []

    # Extract frames at full quality
    for idx, frame_idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps
        frames.append(
            {
                "frame": frame.copy(),  # Ensure independent copy
                "timestamp": timestamp,
                "frame_idx": frame_idx,
                "index": idx,
            }
        )

        # Progress indicator
        progress = min(100, int((idx / len(frame_indices)) * 100))
        print(f"\rExtracting frames: {progress}%", end="", flush=True)

    cap.release()
    print(f"\rExtracted {len(frames)} frames at full resolution")
    return frames


def compute_frame_diff(frame1, frame2) -> float:
    """Compute difference between two frames (optimized)."""
    # Convert to grayscale
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # Resize for faster comparison (smaller = faster)
    size = (160, 120)  # Reduced size for 4x speedup
    gray1 = cv2.resize(gray1, size, interpolation=cv2.INTER_LINEAR)
    gray2 = cv2.resize(gray2, size, interpolation=cv2.INTER_LINEAR)

    # Compute absolute difference using fast method
    diff = cv2.absdiff(gray1, gray2)
    return np.mean(diff)


def compute_diff_pair(args):
    """Helper function for parallel frame difference computation (multiprocessing-safe)."""
    idx, frame1, frame2 = args
    diff = compute_frame_diff(frame1, frame2)
    return idx, diff


def detect_slide_changes_parallel(
    frames: list, threshold: float, min_duration: float
) -> list:
    """Detect frames where slides change using multiprocessing for true parallelism."""
    if not frames:
        return []

    slides = []
    slides.append(frames[0])  # First frame is always a slide
    last_slide_time = frames[0]["timestamp"]

    # Prepare pairs for parallel processing
    pairs = []
    for i in range(1, len(frames)):
        pairs.append((i, frames[i - 1]["frame"], frames[i]["frame"]))

    # Compute differences in parallel using ProcessPoolExecutor (bypasses GIL)
    print(f"Computing frame differences using {MAX_WORKERS} CPU processes...")
    differences = [0] * len(frames)  # Initialize with 0 for first frame

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(compute_diff_pair, pair): pair for pair in pairs}
        completed = 0

        for future in as_completed(futures):
            idx, diff = future.result()
            differences[idx] = diff
            completed += 1

            # Progress indicator
            progress = int((completed / len(pairs)) * 100)
            if completed % 50 == 0 or progress == 100:  # Less frequent updates
                print(f"\rAnalyzing frames: {progress}%", end="", flush=True)

    print(f"\rAnalyzed {len(pairs)} frame transitions")

    # Detect slides based on computed differences (with transition skip)
    for i in range(1, len(frames)):
        diff = differences[i]
        current_time = frames[i]["timestamp"]

        # Check if difference is significant and enough time has passed
        if diff > threshold and (current_time - last_slide_time) >= min_duration:
            # Look ahead to find stable frame after transition (if available)
            stable_frame_idx = i
            transition_skip_time = TRANSITION_SKIP

            # Try to find a frame TRANSITION_SKIP seconds ahead for stability
            for j in range(i + 1, len(frames)):
                if frames[j]["timestamp"] >= current_time + transition_skip_time:
                    stable_frame_idx = j
                    break

            # Use the stable frame (or current if no future frame available)
            slides.append(frames[stable_frame_idx])
            last_slide_time = frames[stable_frame_idx]["timestamp"]
            print(
                f"\rDetected slide at {frames[stable_frame_idx]['timestamp']:.1f}s (diff: {diff:.1f})",
                end="",
                flush=True,
            )

    print(f"\nDetected {len(slides)} unique slides (with transition skip)")
    return slides


def save_as_pdf(slides: list, output_path: Path):
    """Save slides as PDF with OCR text layer for selectable text."""
    if not slides:
        print("No slides to save as PDF")
        return

    print("Converting slides to searchable PDF with OCR...")
    temp_dir = tempfile.mkdtemp()

    try:
        # Process slides with OCR in parallel
        def process_slide_ocr(args):
            idx, slide = args
            # Save temporary image at full quality
            temp_img = os.path.join(temp_dir, f"slide_{idx:04d}.png")
            cv2.imwrite(temp_img, slide["frame"], [cv2.IMWRITE_PNG_COMPRESSION, 0])

            # Load image for OCR
            pil_img = Image.open(temp_img)

            # Enhance image for better OCR accuracy
            from PIL import ImageEnhance

            # Increase contrast slightly for better text detection
            enhancer = ImageEnhance.Contrast(pil_img)
            pil_img_enhanced = enhancer.enhance(1.2)
            # Increase sharpness for clearer text edges
            sharpener = ImageEnhance.Sharpness(pil_img_enhanced)
            pil_img_enhanced = sharpener.enhance(1.5)

            # Perform OCR with optimal settings
            # PSM 3 = Fully automatic page segmentation (best for presentations)
            # OEM 3 = Default OCR Engine Mode (best accuracy)
            custom_config = r"--oem 3 --psm 3 -c preserve_interword_spaces=1"
            ocr_data = pytesseract.image_to_data(
                pil_img_enhanced,
                output_type=pytesseract.Output.DICT,
                config=custom_config,
            )

            return idx, temp_img, ocr_data, pil_img.size

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            ocr_results = list(executor.map(process_slide_ocr, enumerate(slides)))

        # Sort by index to maintain order
        ocr_results.sort(key=lambda x: x[0])

        # Create PDF with OCR text layer
        from reportlab.pdfgen import canvas as pdf_canvas
        import io

        pdf_pages = []

        for idx, temp_img, ocr_data, img_size in ocr_results:
            # Create a page with image
            packet = io.BytesIO()
            width, height = img_size

            # Create canvas with image dimensions
            c = pdf_canvas.Canvas(packet, pagesize=(width, height))

            # Draw the image first
            c.drawImage(
                temp_img, 0, 0, width=width, height=height, preserveAspectRatio=True
            )

            # Add invisible text layer with precise positioning
            n_boxes = len(ocr_data["text"])

            for i in range(n_boxes):
                # Get confidence level
                conf = (
                    int(ocr_data["conf"][i])
                    if str(ocr_data["conf"][i]).isdigit()
                    else 0
                )

                # Use high confidence threshold for clean results
                if conf > 70:
                    text = ocr_data["text"][i]

                    # Skip empty or whitespace-only text
                    if not text or not text.strip():
                        continue

                    # Get OCR bounding box coordinates
                    x = float(ocr_data["left"][i])
                    y_top = float(ocr_data["top"][i])
                    box_width = float(ocr_data["width"][i])
                    box_height = float(ocr_data["height"][i])

                    # Skip boxes that are too small (likely noise)
                    if box_width < 5 or box_height < 5:
                        continue

                    # Convert to PDF coordinates (origin at bottom-left)
                    # Add slight offset for baseline alignment
                    y = height - y_top - box_height * 0.85

                    # Calculate optimal font size
                    # Use box height and account for descenders/ascenders
                    font_size = box_height * 0.95

                    # Ensure readable minimum size
                    if font_size < 1:
                        continue

                    # Set invisible text (will be selectable but not visible)
                    c.setFillColorRGB(0, 0, 0, alpha=0)
                    c.setFont("Helvetica", font_size)

                    # Calculate text width with current font
                    calculated_width = c.stringWidth(text, "Helvetica", font_size)

                    # Apply horizontal scaling to match OCR box width precisely
                    if calculated_width > 0 and box_width > 0:
                        scale_factor = box_width / calculated_width

                        # Use scaling transform for precise fit
                        c.saveState()
                        c.translate(x, y)
                        c.scale(scale_factor, 1.0)
                        c.drawString(0, 0, text)
                        c.restoreState()
                    else:
                        # Fallback to simple positioning
                        c.drawString(x, y, text)

            c.save()
            packet.seek(0)
            pdf_pages.append(packet)

            progress = int(((idx + 1) / len(ocr_results)) * 100)
            print(f"\rProcessing OCR: {progress}%", end="", flush=True)

        print(f"\rMerging {len(pdf_pages)} pages into final PDF...")

        # Merge all pages
        from PyPDF2 import PdfWriter, PdfReader

        writer = PdfWriter()

        for packet in pdf_pages:
            reader = PdfReader(packet)
            writer.add_page(reader.pages[0])

        with open(output_path, "wb") as output_file:
            writer.write(output_file)

        print(f"\n✓ Saved searchable PDF with selectable text: {output_path}")

    finally:
        # Cleanup
        try:
            for file in os.listdir(temp_dir):
                os.remove(os.path.join(temp_dir, file))
            os.rmdir(temp_dir)
        except Exception:
            pass


def main():
    print("=" * 50)
    print("Video Slides Extractor (CPU-Optimized)")
    print("=" * 50)

    # Check dependencies first
    check_dependencies()

    # Verify video file exists
    if not VIDEO_PATH.exists():
        print("\n❌ ERROR: Video file not found!")
        print(f"Expected: {VIDEO_PATH}")
        print("\nPlease:")
        print(f"  1. Place your video file in: {SCRIPT_DIR}")
        print("  2. Update VIDEO_FILE config if using different filename")
        print("\nSupported formats: .mp4, .avi, .mkv, .mov, .wmv, .flv, etc.")
        sys.exit(1)

    print(f"\n📹 Input: {VIDEO_PATH.name}")
    print(f"📄 Output: {OUTPUT_PDF.name}")
    print(
        f"⚙️  Settings: skip={SKIP_SECONDS}s, threshold={DIFF_THRESHOLD}, min_duration={MIN_SLIDE_DURATION}s"
    )
    print(f"⚡ Parallel workers: {MAX_WORKERS}")
    print()

    # Extract frames
    print("[1/3] Extracting frames from video...")
    frames = extract_frames_optimized(VIDEO_PATH, SKIP_SECONDS)

    # Detect slide changes with parallel processing
    print("[2/3] Detecting slide changes (parallel)...")
    slides = detect_slide_changes_parallel(frames, DIFF_THRESHOLD, MIN_SLIDE_DURATION)

    if not slides:
        print("\n⚠️  No slides detected!")
        print("Try adjusting:")
        print(f"  - Lower DIFF_THRESHOLD (currently {DIFF_THRESHOLD}, try 15-20)")
        print(f"  - Lower SKIP_SECONDS (currently {SKIP_SECONDS}, try 1)")
        sys.exit(1)

    # Save as PDF
    print("[3/3] Creating searchable PDF with OCR...")
    save_as_pdf(slides, OUTPUT_PDF)

    print()
    print("=" * 50)
    print("✅ Done! Output file created:")
    print(f"  📄 {OUTPUT_PDF}")
    print("=" * 50)


if __name__ == "__main__":
    multiprocessing.freeze_support()  # Required for Windows multiprocessing
    main()
