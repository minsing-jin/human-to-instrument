"""Canonical data schemas for clip banks, EDL JSON, and verification reports."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


RemixMode = Literal["rap_beat", "dialogue_musical", "melodic_instrument", "flow_mashup"]
ClipRole = Literal["phrase", "vowel", "percussion"]
TrackRole = Literal["melody", "phrase", "bass", "percussion"]
PitchMode = Literal["follow_guide", "flatten_and_shift", "preserve_contour", "none"]
AspectRatio = Literal["9:16", "1:1", "16:9"]


class SourceMedia(BaseModel):
    id: str
    path: str
    audio_path: str
    duration_ms: int
    fps: float = 30.0
    width: int = 1280
    height: int = 720
    has_video: bool = True


class ClipCandidate(BaseModel):
    id: str
    source_id: str
    start_ms: int
    end_ms: int
    vowel_start_ms: int
    vowel_end_ms: int
    duration_ms: int
    role: ClipRole
    f0_hz: float = 0.0
    f0_midi: float = 0.0
    f0_confidence: float = 0.0
    rms_db: float = -30.0
    zcr: float = 0.0
    spectral_centroid: float = 0.0
    text: str = ""
    thumbnail_path: str | None = None


class MusicAnalysis(BaseModel):
    path: str
    duration_ms: int
    bpm: float
    beat_times_ms: list[int] = Field(default_factory=list)
    melody_notes: list[dict] = Field(default_factory=list)  # {start_ms, end_ms, midi}


class ClipBank(BaseModel):
    version: str = "1.0"
    sources: list[SourceMedia] = Field(default_factory=list)
    clips: list[ClipCandidate] = Field(default_factory=list)
    reference_music: MusicAnalysis | None = None


class PanelRect(BaseModel):
    x: float = 0.0
    y: float = 0.0
    w: float = 1.0
    h: float = 1.0


class VisualFX(BaseModel):
    flip_h: bool = False
    reverse: bool = False
    zoom_punch: float = 1.0
    flash: bool = False
    # Source-frame crop (x, y, w, h) normalized 0..1, applied before panel scaling (e.g. zoom onto a speaker's face)
    crop: tuple[float, float, float, float] | None = None


class TimelineEvent(BaseModel):
    id: str
    source_id: str
    clip_id: str
    clip_start_ms: int
    clip_end_ms: int
    timeline_start_ms: int
    timeline_end_ms: int
    text: str = ""
    source_f0_hz: float = 0.0
    target_midi: int | None = None
    pitch_mode: PitchMode = "preserve_contour"
    pitch_shift_st: float = 0.0
    fit_duration: bool = False
    # One syllable of a catchphrase sung on one note of the original melody: time-stretch range widens to
    # [0.45, 2.2] regardless of pitch_mode, and the full-phrase completion gate does not apply.
    sung_note: bool = False
    # Apply pitch_shift_st and the timeline length exactly (the whole clip is retimed, nothing is trimmed)
    exact_shift: bool = False
    # Lead-in before the accent (soft "엄..." / "아..."): the clip starts early so the accent, not the start, is on the beat
    pickup_ms: int = 0
    # False = visual-only B-roll cut (not mixed, not verified)
    audio: bool = True
    gain_db: float = 0.0
    pan: float = 0.0
    visual_fx: VisualFX = Field(default_factory=VisualFX)


class Track(BaseModel):
    id: str
    role: TrackRole
    panel: PanelRect = Field(default_factory=PanelRect)
    events: list[TimelineEvent] = Field(default_factory=list)


class BackingTrack(BaseModel):
    type: Literal["preset", "user", "none"] = "preset"
    preset_id: str | None = "funk_130"
    path: str | None = None
    guide_vocals_path: str | None = None
    gain_db: float = -4.0
    beat_offset_ms: int = 0


class Caption(BaseModel):
    start_ms: int
    end_ms: int
    text: str
    style: Literal["impact_pop", "karaoke", "subtle"] = "impact_pop"


class EDL(BaseModel):
    version: str = "1.0"
    mode: RemixMode = "melodic_instrument"
    bpm: float = 130.0
    key: str = "C minor"
    aspect_ratio: AspectRatio = "9:16"
    duration_ms: int = 16000
    sources: list[SourceMedia] = Field(default_factory=list)
    backing_track: BackingTrack = Field(default_factory=BackingTrack)
    tracks: list[Track] = Field(default_factory=list)
    captions: list[Caption] = Field(default_factory=list)


class VerificationIssue(BaseModel):
    event_id: str | None = None
    track_id: str | None = None
    kind: Literal[
        "beat_drift", "backing_beat_mismatch", "pitch_error", "pitch_instability",
        "key_mismatch", "metallic_artifact", "phrase_truncation", "clipping",
        "loudness", "av_drift", "black_frame", "low_vocal_snr", "high_vocal_snr",
        "audio_critic_fail",
    ]
    severity: Literal["error", "warning"]
    measured: float
    target: float
    delta: float
    suggestion: str


class AudioCriticResult(BaseModel):
    model: str
    beat_sync_score: int = 0
    pitch_match_score: int = 0
    voice_clarity_score: int = 0
    naturalness_score: int = 0
    musical_comedy_score: int = 0
    passed: bool = False
    verdict: str = ""
    timestamped_issues: list[str] = Field(default_factory=list)
    recommended_patches: list[dict] = Field(default_factory=list)


class VerificationReport(BaseModel):
    passed: bool
    pass_number: int = 1
    beat_median_err_ms: float
    beat_p90_err_ms: float
    backing_beat_median_err_ms: float = 0.0
    pitch_median_err_cents: float
    pitch_p90_err_cents: float
    pitch_in_tune_pct: float = 100.0
    harmonic_consonance: float = 1.0
    vocal_to_backing_snr_db: float = 0.0
    metallic_artifact_ratio: float = 0.0
    truncated_phrase_count: int = 0
    lufs_approx: float
    true_peak_db: float
    av_drift_ms: float
    issues: list[VerificationIssue] = Field(default_factory=list)
    diag_audio_path: str | None = None
    diag_storyboard_path: str | None = None
    audio_critic: AudioCriticResult | None = None
    gemini_critique: str | None = None
