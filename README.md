# Bulk Image Generator

A Python command-line tool for generating and enhancing images in single-prompt or bulk-prompt workflows.

## Features

- Single prompt image generation
- Bulk prompt generation
- Image enhancement and upscaling workflows
- Hugging Face Inference API support
- Local output organization in `generated_images/`

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your API keys to `.env`, then run:

```bash
python gen.py
```

Generated images and local input images are intentionally ignored by Git.
