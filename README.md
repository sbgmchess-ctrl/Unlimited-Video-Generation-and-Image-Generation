# Unlimited Video, Audio & Image Generation Studio

**[Open in Google Colab](https://colab.research.google.com/github/sbgmchess-ctrl/Unlimited-Video-Generation-and-Image-Generation/blob/main/run.ipynb)**

A self-contained Gradio web studio built with Hugging Face `diffusers` for generating AI videos with synchronized audio tracks and high-resolution images on a free Google Colab T4 GPU (15 GB VRAM).

## Included Models

### Video & Synchronized Audio
- **Wan 2.2 TI2V-5B** (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`)
- **Wan 2.1 T2V-1.3B** (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`)
- **LTX-Video 0.9.7 Distilled** (`Lightricks/LTX-Video-0.9.7-distilled`)
- **CogVideoX-5B** (`THUDM/CogVideoX-5b`)
- **Auto-Synced Audio Track** (`cvssp/audioldm2-music` + `ffmpeg` muxing)

### Image Generation
- **FLUX.1 Schnell** (`black-forest-labs/FLUX.1-schnell`)
- **Stable Diffusion XL 1.0** (`stabilityai/stable-diffusion-xl-base-1.0`)
- **Stable Diffusion 3.5 Medium** (`stabilityai/stable-diffusion-3.5-medium`)

## Quick Start (Google Colab)

1. Tap **[Open in Google Colab](https://colab.research.google.com/github/sbgmchess-ctrl/Unlimited-Video-Generation-and-Image-Generation/blob/main/run.ipynb)** above.
2. Go to **Runtime → Change runtime type** and verify **T4 GPU** is selected.
3. Tap **Runtime → Run all** to automatically clone this repository, install dependencies, and launch the Gradio interface.
4. Open the public **`https://....gradio.live`** link printed in the output of the second cell.

## Repository Structure

- `app.py` — Standalone Gradio interface with automatic VRAM cleanup and CPU offloading for 15 GB GPUs.
- `requirements.txt` — Python dependencies (`diffusers`, `transformers`, `accelerate`, `gradio`, `imageio[ffmpeg]`).
- `run.ipynb` — Automated Google Colab launcher notebook.
