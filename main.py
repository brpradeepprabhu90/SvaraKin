import os
import shutil
import uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
import edge_tts

app = FastAPI(title="SvaraKin API")
WORK_DIR = Path("temp_jobs")
WORK_DIR.mkdir(exist_ok=True)

async def generate_base_child_tts(text:str, output_path: Path):
    """Generate TTS for base child voice using edge_tts."""
    communicate = edge_tts.Communicate(text, "en-US-AnaNeural")
    await communicate.save(output_path)

def run_rvc_blend_and_convert(
    mother_audio:Path,
    father_audio:Path,
    base_tts_audio:Path,
    pitch: int,
    blend_ratio: float,
    output_wav:Path
) -> None:
    """Run RVC blending and convert to WAV format."""
    # Placeholder for the actual RVC blending logic
    # This function should implement the blending of mother and father audio
    # with the base TTS audio based on the provided pitch and blend ratio.
    # The final output should be saved to output_wav.
    shutil.copy(base_tts_audio, output_wav)  # For demonstration, just copy the base TTS audio

@app.post("/generate-kid-voice/", response_class=FileResponse)
async def generate_kid_voice(
    mother_audio: UploadFile = File(...,description="Upload the mother's audio file in WAV format."),
    father_audio: UploadFile = File(...,description="Upload the father's audio file in WAV format."),
    text: str = File(...,description="Hi mom and dad, I am your child. I love you both very much. Please take care of me and help me grow up healthy and happy."),
    pitch: int = File(...,description="Pitch adjustment for the generated kid's voice. Use positive values to increase pitch and negative values to decrease pitch."),
    blend_ratio: float = File(...,description="Blend ratio for the generated kid's voice. Use a value between 0 and 1, where 0 is all father and 1 is all mother."  )
):
    """Generate a kid's voice by blending mother and father audio with TTS."""
    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    mother_audio_path = job_dir / f"mother_{mother_voice.filename}"
    father_audio_path = job_dir / f"father_{father_voice.filename}"
    base_tts_audio_path = job_dir / "base_child.wav"
    output_wav_path = job_dir / "output_kid_voice.wav"

    # Save uploaded files
    with open(mother_audio_path, "wb") as f:
        shutil.copyfileobj(mother_audio.file, f)
    
    with open(father_audio_path, "wb") as f:
        shutil.copyfileobj(father_audio.file, f)

    # Generate base child TTS
    await generate_base_child_tts(text, base_tts_audio_path)

    # Run RVC blending and convert to WAV
    run_rvc_blend_and_convert(
        mother_audio=mother_audio_path,
        father_audio=father_audio_path,
        base_tts_audio=base_tts_audio_path,
        pitch=pitch,
        blend_ratio=blend_ratio,
        output_wav=output_wav_path
    )

    return FileResponse(output_wav_path, media_type="audio/wav", filename="kid_voice.wav")