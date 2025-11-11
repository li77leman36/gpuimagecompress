# GPU Image Compressor GUI

This utility provides a simple desktop interface for batch converting PNG and JPEG folders using NVIDIA's GPU-accelerated nvImageCodec library.

## Requirements

- NVIDIA GPU with CUDA 12-capable drivers  
- Python 3.9+ recommended
- Python dependencies (install with `python3 -m pip install --user -r tools/requirements.txt`)

## Features

- Recursively loads PNG/JPEG images from an input folder
- Preserves folder structure in a chosen output directory
- Encodes to JPEG (with adjustable quality) or PNG
- Runs encode operations on the GPU via nvImageCodec
- Background worker thread keeps the GUI responsive
- Progress bar, log window, and cancellation control

## Usage

```bash
python3 tools/gpu_image_compressor_gui.py \
    --input /path/to/source_images \
    --output /path/to/compressed_images
```

You can also launch without arguments and choose folders through the GUI. Adjust the target format and JPEG quality as needed, then click **Start Compression**.

## Notes

- JPEG quality slider is ignored when the PNG output format is selected (PNG is lossless).
- Errors for individual files are reported in the log pane while processing continues.
- Cancelling stops new files from processing but does not delete already written outputs.

