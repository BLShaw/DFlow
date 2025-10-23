# DFlow - AI Image Generation with Diffusion Models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces)

> An AI-powered image generation application using diffusion models and Gradio interface.


## Overview

DFlow is an AI image generation application that leverages Stable Diffusion models to create images from text prompts. It provides a user-friendly Gradio web interface for generating high-quality images with customizable parameters.

## Features

- 🎨 Generate images from text prompts using Stable Diffusion
- 🧠 Optimized for both local use and Hugging Face Spaces deployment
- 🛠️ Customizable parameters (inference steps, guidance scale, dimensions)
- ✂️ Negative prompting to avoid unwanted elements
- 🔢 Seed control for reproducible results
- 📸 Example prompts for quick testing
- ⚡ Optimized memory usage with attention slicing

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/BLShaw/dflow.git
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Local Development
Run the main application:
```bash
python main.py
```

### Hugging Face Spaces Deployment
For deployment on Hugging Face Spaces, use:
```bash
python app.py
```

## Parameters

- **Prompt**: Description of what you want to generate
- **Negative Prompt**: Elements to avoid in the output
- **Inference Steps**: Number of denoising steps (more = better quality but slower)
- **Guidance Scale**: How strongly the model follows the prompt
- **Height/Width**: Dimensions of the generated image
- **Seed**: Random seed for reproducibility

## Model

This application uses the Stable Diffusion v1.5 model from RunwayML with a custom Euler Ancestral scheduler for improved image quality.

## Architecture

- **Backend**: PyTorch with Diffusers library
- **Frontend**: Gradio web interface
- **Model**: runwayml/stable-diffusion-v1-5 with Euler Ancestral Discrete Scheduler

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/feature`)
3. Commit your changes (`git commit -m 'Add feature'`)
4. Push to the branch (`git push origin feature/feature`)
5. Open a Pull Request

## Acknowledgments

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers) for the diffusion models
- [Gradio](https://gradio.app/) for the web interface
- [Stable Diffusion](https://stability.ai/stable-diffusion) for the foundational model