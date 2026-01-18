# Video Slides Extractor (OCR + Parallel)

Extract slides from video lectures/presentations with **searchable PDF** output (selectable/highlightable text).

## Features

- 🔍 **Searchable PDF**: OCR text layer for highlighting and copying
- ⚡ **Multi-core parallel**: Uses all CPU cores
- 📄 **High quality**: Full resolution, no artifacts
- 🎯 **Smart detection**: Skips transition animations

## Requirements

1. **Python 3.7+**

2. **Tesseract OCR** (required):
   - Windows: https://github.com/UB-Mannheim/tesseract/wiki
   - Or: `choco install tesseract` / `scoop install tesseract`
   - Restart terminal after install

3. **Install Python packages**:
   pip install -r requirements.txt

## Usage

1. Place your video file in this folder (named as `video.mp4` or adjust config)
2. (Optional) Edit `extract_slides_cpu.py` to adjust video filename or detection settings
3. Run: `python extract_slides_cpu.py`
4. Get: `slides.pdf` (searchable with OCR text)

## Troubleshooting

- **Too few slides?** Lower `DIFF_THRESHOLD` (try 15-20)
- **Too many slides?** Raise `DIFF_THRESHOLD` (try 40-50)
- **Missing transitions?** Lower `SKIP_SECONDS` (try 1)

## Supported Formats

MP4, AVI, MKV, MOV, WMV, FLV, WebM

## Note

For YouTube videos, download them first using one of these free tools, then place the video file in this folder:

**Recommended free YouTube downloaders:**
- **SSYouTube** - https://ssyoutube.rip/en-a1/ (paste link directly, no installation)
- **TurboScribe** - https://turboscribe.ai/downloader/youtube/video (fast, paste link directly)
- **4K Video Downloader** - https://youtube.4kdownload.com/ (desktop app, best quality up to 4K)
- **YTDown** - https://ytdown.to/en2/ (online, paste link directly)
- **Media Mister** - https://www.mediamister.com/free-youtube-video-downloader (online, supports Shorts)
- **YT1D** - https://yt1d.com/en401/ (paste link directly, up to 4K)
- **ClipGrab** - https://clipgrab.org/ (simple desktop app)
- **DVDVideoSoft** - https://www.dvdvideosoft.com/free-youtube-download-en5 (supports playlists)
- **Allavsoft** - https://www.allavsoft.com/ (desktop, 1000+ sites)
- **ScreenApp** - https://screenapp.io/features/youtube-4k-downloader (online with AI features)

Choose any of these tools to download your YouTube video, then use this script to extract slides.

MIT
