import shutil
import threading
import uuid
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import parselmouth
import soundfile as sf
import torch
from chatterbox.tts import ChatterboxTTS
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from parselmouth.praat import call

app = FastAPI(title="SvaraKin API")
WORK_DIR = Path("temp_jobs")
WORK_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading ChatterboxTTS on {DEVICE}...")
model = ChatterboxTTS.from_pretrained(device=DEVICE)
model_lock = threading.Lock()


class Gender(str, Enum):
    boy = "boy"
    girl = "girl"


def get_acoustic_profile(age: int, gender: Gender) -> tuple[float, float, float]:
    """Returns (target_median_f0_hz, formant_shift_ratio, default_blend_ratio)."""
    if gender == Gender.boy:
        if age <= 5:
            return 300.0, 1.18, 0.35
        elif age <= 9:
            return 270.0, 1.13, 0.30
        elif age <= 12:
            return 215.0, 1.08, 0.25
        elif age <= 15:
            return 155.0, 1.02, 0.15
        else:
            return 125.0, 1.00, 0.10
    else:  # Gender.girl
        if age <= 5:
            return 285.0, 1.20, 0.70
        elif age <= 9:
            return 260.0, 1.15, 0.75
        elif age <= 12:
            return 240.0, 1.10, 0.80
        elif age <= 15:
            return 225.0, 1.05, 0.85
        else:
            return 215.0, 1.00, 0.85


def blend_norm(a: torch.Tensor, b: torch.Tensor, wa: float, wb: float) -> torch.Tensor:
    """Blends two embeddings while preserving original vector magnitude."""
    mixed = wa * a + wb * b
    target_norm = wa * a.norm(dim=-1, keepdim=True) + wb * b.norm(dim=-1, keepdim=True)
    return mixed * (target_norm / (mixed.norm(dim=-1, keepdim=True) + 1e-8))


def apply_age_and_gender_shift(
    wav: np.ndarray, sr: int, target_f0: float, formant_ratio: float
) -> np.ndarray:
    """Shifts pitch to exact target Hz + adjusts vocal tract formants using Praat PSOLA."""
    sound = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    shifted = call(
        sound,
        "Change gender",
        75.0,           # pitch floor (Hz)
        600.0,          # pitch ceiling (Hz)
        formant_ratio,  # formant shift ratio (>1.0 = shorter pediatric vocal tract)
        target_f0,      # new median pitch (Hz)
        1.0,            # pitch range factor
        1.0,            # duration factor
    )
    return shifted.values[0].astype(np.float32)


def run_chatterbox_blend(
    mother_audio: Path,
    father_audio: Path,
    text: str,
    age: int,
    gender: Gender,
    blend_ratio: Optional[float],
    output_wav: Path,
) -> None:
    target_f0, formant_ratio, default_blend = get_acoustic_profile(age, gender)
    ratio = default_blend if blend_ratio is None else blend_ratio

    with model_lock, torch.no_grad():
        if ratio >= 0.5:
            first_audio, second_audio = father_audio, mother_audio
            w_first, w_second = (1.0 - ratio), ratio
        else:
            first_audio, second_audio = mother_audio, father_audio
            w_first, w_second = ratio, (1.0 - ratio)

        # 1. Extract first parent's embeddings
        model.prepare_conditionals(str(first_audio), exaggeration=0.5)
        t3_first = model.conds.t3.speaker_emb.detach().clone()
        gen_first = (
            model.conds.gen["embedding"].detach().clone()
            if "embedding" in model.conds.gen
            else None
        )

        # 2. Extract second (dominant) parent's embeddings
        model.prepare_conditionals(str(second_audio), exaggeration=0.5)
        t3_second = model.conds.t3.speaker_emb.detach().clone()
        gen_second = (
            model.conds.gen["embedding"].detach().clone()
            if "embedding" in model.conds.gen
            else None
        )

        # 3. Blend embeddings with norm preservation
        model.conds.t3.speaker_emb = blend_norm(t3_first, t3_second, w_first, w_second)
        if gen_first is not None and gen_second is not None:
            model.conds.gen["embedding"] = blend_norm(gen_first, gen_second, w_first, w_second)

        # 4. Generate speech
        wav_tensor = model.generate(text, exaggeration=0.7, cfg_weight=0.35)

    wav = wav_tensor.squeeze().cpu().numpy().astype(np.float32)
    sr = model.sr

    # 5. Apply age & gender pitch + formant shift
    wav = apply_age_and_gender_shift(wav, sr, target_f0, formant_ratio)

    # 6. Save final WAV
    sf.write(str(output_wav), wav, sr)


@app.post("/generate-kid-voice/", response_class=FileResponse)
async def generate_kid_voice(
    background_tasks: BackgroundTasks,
    mother_audio: UploadFile = File(..., description="Mother's audio file (.wav)."),
    father_audio: UploadFile = File(..., description="Father's audio file (.wav)."),
    age: int = Form(6, ge=3, le=18, description="Child's age in years (3 to 18)."),
    gender: Gender = Form(Gender.boy, description="Child's gender ('boy' or 'girl')."),
    text: str = Form("Hi mom and dad, I am your child. I love you both very much.", description="Text to speak."),
    blend_ratio: Optional[float] = Form(
        None,
        ge=0.0,
        le=1.0,
        description="Optional override: 0.0 = 100% Father, 1.0 = 100% Mother. Leave empty for automatic age/gender blend.",
    ),
):
    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        mother_audio_path = job_dir / f"mother_{mother_audio.filename}"
        father_audio_path = job_dir / f"father_{father_audio.filename}"
        output_wav_path = job_dir / "output_kid_voice.wav"

        with open(mother_audio_path, "wb") as f:
            shutil.copyfileobj(mother_audio.file, f)
        with open(father_audio_path, "wb") as f:
            shutil.copyfileobj(father_audio.file, f)

        run_chatterbox_blend(
            mother_audio=mother_audio_path,
            father_audio=father_audio_path,
            text=text,
            age=age,
            gender=gender,
            blend_ratio=blend_ratio,
            output_wav=output_wav_path,
        )

        background_tasks.add_task(shutil.rmtree, job_dir, ignore_errors=True)
        return FileResponse(output_wav_path, media_type="audio/wav", filename="kid_voice.wav")

    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))