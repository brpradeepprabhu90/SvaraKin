# SvaraKin API

A FastAPI-based text-to-speech service that generates unique child voices by blending parent voice characteristics using Real-World Voice Conversion (RVC) technology.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [Configuration](#configuration)
- [Requirements](#requirements)
- [Troubleshooting](#troubleshooting)

## Overview

SvaraKin API allows you to create synthetic voices that blend the vocal characteristics of two parent voices (e.g., mother and father) to generate a unique child voice. The system uses:

- **FastAPI** for the REST API
- **edge-tts** for base text-to-speech generation
- **RVC (Retrieval-based Voice Conversion)** for voice blending and pitch control

## Features

- 🎭 Voice blending from two parent audio samples
- 🔊 Adjustable pitch for gender-appropriate child voices
- 🎛️ Blend ratio control (0.0 = all father, 1.0 = all mother)
- 💾 Asynchronous job processing for large audio files
- 📁 Automatic temporary file management

## Installation

### Prerequisites

Before installing, ensure you have:

- Python 3.8 or higher
- pip package manager
- Edge TTS runtime (Edge browser or standalone runtime)

### Step 1: Clone the Repository

```bash
cd D:\Project\AAC
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

**Windows:**
```bash
# For PowerShell
.\venv\Scripts\Activate.ps1

# For Command Prompt
.\venv\Scripts\activate.bat
```

**Other Systems:**
```bash
source venv/bin/activate  # Linux/Mac
```

### Step 4: Install Dependencies

Install the required Python packages:

```bash
pip install fastapi uvicorn edge-tts python-multipart
```

If you have RVC-related tools installed elsewhere, make sure they're accessible from your system PATH.

### Step 5: Verify Installation

Create a test file to verify Python and pip are working correctly:

```bash
python -c "import fastapi; import edge_tts; print('✓ All dependencies installed successfully!')"
```

## Usage

### Running the API Server

Start the FastAPI server using uvicorn:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Parameters explained:**
- `--reload`: Auto-reload on code changes (development mode)
- `--host 0.0.0.0`: Listen on all network interfaces
- `--port 8000`: Default API port

### Accessing the API

Once running, visit: http://localhost:8000/docs

This will open the interactive API documentation (Swagger UI) where you can test endpoints directly from your browser.

## API Endpoints

### POST `/generate-kid-voice/`

Generate a child's voice by blending parent audio with text-to-speech.

**Request Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `mother_audio` | File (WAV) | Yes | Upload the mother's audio file in WAV format |
| `father_audio` | File (WAV) | Yes | Upload the father's audio file in WAV format |
| `text` | String | Yes | Text to be converted to speech |
| `pitch` | Integer | Yes | Pitch adjustment (positive = higher, negative = lower) |
| `blend_ratio` | Float | Yes | Blend ratio between 0 and 1 (0 = all father, 1 = all mother) |

**Example cURL Request:**

```bash
curl -X POST "http://localhost:8000/generate-kid-voice/" \
     -F "mother_audio=@/path/to/mother.wav" \
     -F "father_audio=@/path/to/father.wav" \
     -F 'text="Hello, I am your child."' \
     -F "pitch=0" \
     -F "blend_ratio=0.5"
```

## Configuration

### Environment Variables (Optional)

You can customize behavior through environment variables:

```bash
# Server configuration
API_HOST=0.0.0.0  # Default: localhost
API_PORT=8000      # Default: 8000

# Job processing
WORK_DIR=temp_jobs  # Directory for temporary job files
```

### RVC Tool Configuration

If you have custom RVC tools or models, ensure they're installed and accessible:

1. Place your RVC model files in a designated directory
2. Update the `run_rvc_blend_and_convert()` function with actual implementation
3. Adjust paths as needed for your environment

## Requirements

### Python Dependencies

- FastAPI
- Uvicorn (for ASGI server)
- Edge TTS
- Python-multipart
- Pydantic
- Any RVC-related packages/tools used

### System Requirements

- **RAM**: Minimum 2GB, Recommended 4GB+
- **CPU**: Multi-core processor recommended for faster processing
- **Storage**: Sufficient space in `temp_jobs` directory for temporary files
- **Network**: Stable internet connection required for Edge TTS downloads

## Project Structure

```
AAC/
├── main.py              # Main API application
├── README.md            # This documentation
├── temp_jobs/           # Temporary job processing directory
│   └── [job_ids]/      # Individual job files
└── venv/               # Virtual environment (if created)
```

## Troubleshooting

### Common Issues

**Issue: Edge TTS fails to download audio**
- Solution: Ensure internet connection is active and Edge TTS runtime is accessible

**Issue: Voice blending produces unexpected results**
- Solution: Check that both mother and father audio files are valid WAV format

**Issue: Server won't start**
- Solution: 
  1. Verify Python version (>=3.8)
  2. Activate virtual environment before running uvicorn
  3. Check port is not in use: `netstat -ano | findstr :8000`

**Issue: RVC tools not found**
- Solution: Ensure RVC executables are in your system PATH or update code paths

### Getting Help

1. Check the API logs at startup for error messages
2. Visit http://localhost:8000/docs for API status
3. Review FastAPI documentation for framework-specific issues

## Contributing

To contribute to this project:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

[Add your license information here]

## Contact

For questions or support, please contact the development team.

---

**Note**: This project is in development. The `run_rvc_blend_and_convert()` function currently contains placeholder logic that needs to be implemented with actual RVC blending operations.
