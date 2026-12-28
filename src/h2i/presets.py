"""100% CC0 procedural backing tracks and MIDI note patterns (Content-ID safe)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import soundfile as sf


SR = 44100


@dataclass(frozen=True)
class PresetSpec:
    id: str
    name: str
    mode_hint: str
    bpm: float
    key: str
    bars: int
    # Melody notes as (step_16th, duration_16ths, midi_note)
    melody: tuple[tuple[int, int, int], ...]
    # Bass notes as (step_16th, duration_16ths, midi_note)
    bass: tuple[tuple[int, int, int], ...]
    # Percussion steps (16th-note indices per bar, 0..15)
    kick_steps: tuple[int, ...]
    snare_steps: tuple[int, ...]
    hat_steps: tuple[int, ...]
    description: str


PRESETS: dict[str, PresetSpec] = {
    "funk_130": PresetSpec(
        id="funk_130",
        name="Brazilian Funk 4-Bar (130 BPM)",
        mode_hint="flow_mashup",
        bpm=130.0,
        key="C minor",
        bars=4,
        melody=(
            (0, 4, 60), (4, 4, 60), (8, 4, 63), (12, 4, 65),
            (16, 2, 60), (18, 2, 60), (20, 2, 60), (22, 2, 63), (24, 4, 65), (28, 4, 67),
            (32, 4, 64), (36, 4, 64), (40, 4, 67), (44, 4, 69),
            (48, 2, 72), (50, 2, 70), (52, 2, 67), (54, 2, 65), (56, 4, 63), (60, 4, 60),
        ),
        bass=(
            (0, 4, 36), (6, 2, 36), (10, 2, 39), (12, 4, 41),
            (16, 4, 36), (22, 2, 36), (26, 2, 43), (28, 4, 41),
            (32, 4, 36), (38, 2, 39), (42, 2, 41), (44, 4, 43),
            (48, 4, 36), (54, 2, 43), (58, 2, 41), (60, 4, 36),
        ),
        kick_steps=(0, 4, 8, 12),
        snare_steps=(3, 6, 10, 12),
        hat_steps=(0, 2, 4, 6, 8, 10, 12, 14),
        description="Tweenslop/MTG 4-bar funk bounce: Setup -> Stutter -> Lift -> Slam",
    ),
    "musical_110": PresetSpec(
        id="musical_110",
        name="Dramatic Musical (110 BPM, JFF Style)",
        mode_hint="dialogue_musical",
        bpm=110.0,
        key="C minor",
        bars=4,
        melody=(
            (0, 6, 60), (6, 2, 62), (8, 4, 63), (12, 4, 67),
            (16, 6, 68), (22, 2, 67), (24, 4, 65), (28, 4, 63),
            (32, 4, 63), (36, 4, 65), (40, 4, 67), (44, 4, 70),
            (48, 6, 72), (54, 2, 71), (56, 8, 72),
        ),
        bass=(
            (0, 16, 36), (16, 16, 44), (32, 16, 39), (48, 16, 43),
        ),
        kick_steps=(0, 6, 8, 14),
        snare_steps=(4, 12),
        hat_steps=(0, 2, 4, 6, 8, 10, 12, 14),
        description="Dramatic Cm-Ab-Eb-G7 progression leaving space for intact dialogue punchlines",
    ),
    "ytpmv_150": PresetSpec(
        id="ytpmv_150",
        name="OtoMAD / YTPMV Uptempo (150 BPM)",
        mode_hint="melodic_instrument",
        bpm=150.0,
        key="E minor",
        bars=4,
        melody=(
            (0, 2, 64), (2, 2, 67), (4, 2, 71), (6, 2, 72), (8, 2, 71), (10, 2, 67), (12, 4, 64),
            (16, 2, 64), (18, 2, 67), (20, 2, 71), (22, 2, 74), (24, 2, 72), (26, 2, 71), (28, 4, 67),
            (32, 2, 69), (34, 2, 72), (36, 2, 76), (38, 2, 74), (40, 2, 72), (42, 2, 71), (44, 4, 69),
            (48, 2, 71), (50, 2, 74), (52, 2, 76), (54, 2, 74), (56, 2, 71), (58, 2, 67), (60, 4, 64),
        ),
        bass=(
            (0, 4, 40), (4, 4, 40), (8, 4, 43), (12, 4, 47),
            (16, 4, 40), (20, 4, 40), (24, 4, 43), (28, 4, 45),
            (32, 4, 45), (36, 4, 45), (40, 4, 48), (44, 4, 47),
            (48, 4, 47), (52, 4, 43), (56, 4, 42), (60, 4, 40),
        ),
        kick_steps=(0, 4, 8, 12),
        snare_steps=(4, 12),
        hat_steps=(2, 6, 10, 14),
        description="High-energy 150 BPM YTPMV/Hamjeong-Card arpeggio with 1/8 note melodic chops",
    ),
    "boombap_95": PresetSpec(
        id="boombap_95",
        name="Boom-Bap Rap Mashup (95 BPM)",
        mode_hint="flow_mashup",
        bpm=95.0,
        key="A minor",
        bars=4,
        melody=(
            (0, 4, 57), (4, 4, 60), (8, 4, 64), (12, 4, 62),
            (16, 4, 57), (20, 4, 60), (24, 4, 62), (28, 4, 60),
            (32, 4, 57), (36, 4, 60), (40, 4, 64), (44, 4, 67),
            (48, 4, 64), (52, 4, 62), (56, 4, 60), (60, 4, 57),
        ),
        bass=(
            (0, 6, 33), (6, 2, 33), (10, 6, 36),
            (16, 6, 33), (22, 2, 38), (26, 6, 36),
            (32, 6, 33), (38, 2, 36), (42, 6, 40),
            (48, 6, 38), (54, 2, 36), (58, 6, 33),
        ),
        kick_steps=(0, 7, 10),
        snare_steps=(4, 12),
        hat_steps=(0, 2, 4, 6, 8, 10, 12, 14),
        description="Classic 95 BPM hip-hop pocket for rap & dialogue sentence-mixing",
    ),
    "ode_128": PresetSpec(
        id="ode_128",
        name="Ode to Joy Electro (128 BPM, Public Domain)",
        mode_hint="melodic_instrument",
        bpm=128.0,
        key="C major",
        bars=4,
        melody=(
            (0, 4, 64), (4, 4, 64), (8, 4, 65), (12, 4, 67),
            (16, 4, 67), (20, 4, 65), (24, 4, 64), (28, 4, 62),
            (32, 4, 60), (36, 4, 60), (40, 4, 62), (44, 4, 64),
            (48, 6, 64), (54, 2, 62), (56, 8, 62),
        ),
        bass=(
            (0, 8, 36), (8, 8, 43), (16, 8, 43), (24, 8, 36),
            (32, 8, 36), (40, 8, 41), (48, 8, 36), (56, 8, 43),
        ),
        kick_steps=(0, 4, 8, 12),
        snare_steps=(4, 12),
        hat_steps=(2, 6, 10, 14),
        description="Public-domain Beethoven melody so pitch accuracy is immediately unmistakable",
    ),
}


def midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def hz_to_midi(hz: float) -> float:
    if hz <= 0:
        return 0.0
    return float(69.0 + 12.0 * np.log2(hz / 440.0))


def _synth_kick(length_s: float = 0.24) -> np.ndarray:
    t = np.linspace(0, length_s, int(SR * length_s), endpoint=False)
    freq = 155.0 * np.exp(-t * 28.0) + 42.0
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    env = np.exp(-t * 14.0)
    click = np.exp(-t * 180.0) * 0.45
    sig = np.tanh((np.sin(phase) * env + click) * 1.8) * 0.72
    return sig.astype(np.float32)


def _synth_snare(length_s: float = 0.16) -> np.ndarray:
    rng = np.random.default_rng(42)
    n = int(SR * length_s)
    t = np.linspace(0, length_s, n, endpoint=False)
    noise = rng.standard_normal(n) * np.exp(-t * 24.0)
    body = np.sin(2.0 * np.pi * 195.0 * t) * np.exp(-t * 32.0)
    return (np.tanh((noise * 0.55 + body * 0.5) * 1.5) * 0.52).astype(np.float32)


def _synth_hat(length_s: float = 0.06) -> np.ndarray:
    rng = np.random.default_rng(99)
    n = int(SR * length_s)
    t = np.linspace(0, length_s, n, endpoint=False)
    noise = rng.standard_normal(n)
    # Crude high-pass via first difference
    hp = np.diff(noise, prepend=0.0)
    return (hp * np.exp(-t * 65.0) * 0.22).astype(np.float32)


def _synth_bass_note(midi: int, dur_s: float) -> np.ndarray:
    n = max(1, int(SR * dur_s))
    t = np.linspace(0, dur_s, n, endpoint=False)
    hz = midi_to_hz(midi)
    sig = np.sin(2.0 * np.pi * hz * t) * 0.75 + np.sin(4.0 * np.pi * hz * t) * 0.25
    env = np.minimum(1.0, t / 0.01) * np.exp(-t * 3.2)
    fade_out = np.minimum(1.0, (dur_s - t) / 0.015)
    return (np.tanh(sig * env * fade_out * 1.5) * 0.34).astype(np.float32)


def _synth_chord_pad(midi: int, dur_s: float, minor: bool = True) -> np.ndarray:
    n = max(1, int(SR * dur_s))
    t = np.linspace(0, dur_s, n, endpoint=False)
    intervals = (0, 3, 7) if minor else (0, 4, 7)
    sig = np.zeros(n, dtype=np.float64)
    for iv in intervals:
        hz = midi_to_hz(midi + 12 + iv)
        sig += np.sin(2.0 * np.pi * hz * t) * 0.33
    env = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (dur_s - t) / 0.03) * np.exp(-t * 1.5)
    return (sig * env * 0.14).astype(np.float32)


def render_preset_backing(preset_id: str, out_wav: Path, loops: int = 1) -> Path:
    """Synthesize a clean CC0 stereo WAV backing track for the given preset."""
    if preset_id not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_id}'. Available: {list(PRESETS)}")
    p = PRESETS[preset_id]
    step_s = 60.0 / p.bpm / 4.0  # 16th note duration
    total_steps = p.bars * 16 * loops
    total_samples = int(np.ceil(total_steps * step_s * SR)) + SR // 4
    buf = np.zeros(total_samples, dtype=np.float32)

    kick = _synth_kick()
    snare = _synth_snare()
    hat = _synth_hat()
    is_minor = "minor" in p.key.lower()

    def _mix(start_sample: int, sample: np.ndarray, gain: float = 1.0) -> None:
        end = min(len(buf), start_sample + len(sample))
        if end > start_sample:
            buf[start_sample:end] += sample[: end - start_sample] * gain

    for lp in range(loops):
        loop_offset_steps = lp * p.bars * 16
        for bar in range(p.bars):
            bar_offset = loop_offset_steps + bar * 16
            for st in p.kick_steps:
                _mix(int((bar_offset + st) * step_s * SR), kick, 0.95)
            for st in p.snare_steps:
                _mix(int((bar_offset + st) * step_s * SR), snare, 0.80)
            for st in p.hat_steps:
                _mix(int((bar_offset + st) * step_s * SR), hat, 0.65)
        for st, dur, midi in p.bass:
            s0 = int((loop_offset_steps + st) * step_s * SR)
            _mix(s0, _synth_bass_note(midi, dur * step_s), 0.9)
            _mix(s0, _synth_chord_pad(midi, dur * step_s, minor=is_minor), 0.65)

    # Soft limit to -1 dBFS
    buf = np.tanh(buf * 1.15) * 0.85
    stereo = np.stack([buf, buf], axis=1)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), stereo, SR, subtype="PCM_16")
    return out_wav


def list_presets_summary() -> list[dict]:
    return [
        {
            "id": p.id,
            "name": p.name,
            "mode_hint": p.mode_hint,
            "bpm": p.bpm,
            "key": p.key,
            "bars": p.bars,
            "duration_ms": int(p.bars * 4 * (60.0 / p.bpm) * 1000),
            "description": p.description,
        }
        for p in PRESETS.values()
    ]
