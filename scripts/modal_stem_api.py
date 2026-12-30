"""One-command Serverless SOTA Stem Separation API on Modal (BS-RoFormer-1297 / Meta Stem Fission).

Deploy once (~$0.004-$0.009 per song on L40S, zero idle cost, zero local GPU/ML models):
    pip install modal
    modal deploy scripts/modal_stem_api.py
Then set:
    export H2I_STEM_API_URL="https://<your-workspace>--h2i-stem-api-separate.modal.run"

`src/h2i/cloud_api.py` automatically detects `H2I_STEM_API_URL` and routes all vocal/MR splits here.
"""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path

import modal

app = modal.App("h2i-stem-api")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("audio-separator[gpu]", "fastapi[standard]", "python-multipart", "soundfile")
)


@app.function(image=image, gpu="L40S", timeout=180, scaledown_window=60)
@modal.fastapi_endpoint(method="POST")
async def separate(audio: bytes) -> dict:
    """Split uploaded WAV/MP3 into studio-grade (vocals_b64, instrumental_b64) using BS-RoFormer-1297."""
    from audio_separator.separator import Separator

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        in_path = tdir / "input.wav"
        in_path.write_bytes(audio)

        sep = Separator(output_dir=str(tdir), output_format="WAV")
        sep.load_model(model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
        out_files = [tdir / f for f in sep.separate(str(in_path))]

        voc_file = next((p for p in out_files if "vocal" in p.name.lower()), out_files[0])
        inst_file = next((p for p in out_files if p != voc_file), out_files[-1])
        return {
            "model": "BS-RoFormer-1297",
            "vocals_b64": base64.b64encode(voc_file.read_bytes()).decode("ascii"),
            "instrumental_b64": base64.b64encode(inst_file.read_bytes()).decode("ascii"),
        }
