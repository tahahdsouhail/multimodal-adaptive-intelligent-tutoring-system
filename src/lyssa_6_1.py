from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - optional runtime dependency
    cv2 = None

try:
    import mediapipe as mp
except Exception:  # pragma: no cover - optional runtime dependency
    mp = None


_MP_FACE_MESH_API = getattr(getattr(mp, "solutions", None), "face_mesh", None) if mp is not None else None
_MEDIAPIPE_FACE_MESH_IMPORT_ERROR = (
    "This LYSSA build currently uses MediaPipe's legacy FaceMesh API, but the installed "
    "mediapipe package does not expose `mp.solutions.face_mesh`. MediaPipe removed the "
    "Solutions API in versions 0.10.30 and newer. Install a compatible build with: "
    r".\venv\Scripts\python.exe -m pip uninstall -y mediapipe ; "
    r".\venv\Scripts\python.exe -m pip install ""mediapipe<0.10.30"""
)


if _MP_FACE_MESH_API is not None:
    _FACE_MESH_TESSELATION: Tuple[Tuple[int, int], ...] = tuple(tuple(edge) for edge in _MP_FACE_MESH_API.FACEMESH_TESSELATION)
    _FACE_MESH_CONTOURS: Tuple[Tuple[int, int], ...] = tuple(tuple(edge) for edge in _MP_FACE_MESH_API.FACEMESH_CONTOURS)
    _FACE_MESH_IRISES: Tuple[Tuple[int, int], ...] = tuple(tuple(edge) for edge in _MP_FACE_MESH_API.FACEMESH_IRISES)
else:
    _FACE_MESH_TESSELATION = ()
    _FACE_MESH_CONTOURS = ()
    _FACE_MESH_IRISES = ()


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _mean(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    return float(sum(float(x) for x in xs) / max(1, len(xs)))


def _dist3(a: Sequence[float], b: Sequence[float]) -> float:
    return float(math.sqrt((float(a[0]) - float(b[0])) ** 2 + (float(a[1]) - float(b[1])) ** 2 + (float(a[2]) - float(b[2])) ** 2))


@dataclass(frozen=True, slots=True)
class MicroMuscleChannel:
    key: str
    anatomical_group: str
    facs_au: str
    description: str


@dataclass(frozen=True, slots=True)
class EmotionProfile:
    threshold: float
    weights: Dict[str, float]
    note: str = ""


@dataclass(slots=True)
class LyssaEmotionFrame:
    timestamp: float
    channels_raw: Dict[str, float]
    channels_delta: Dict[str, float]
    emotion_scores: Dict[str, float]
    triggered_emotions: List[str]
    dominant_emotion: str
    baseline_ready: bool
    zeus_signals: List["ZeusTrainingSignal"]
    face_landmarks: Tuple[Tuple[float, float, float], ...]
    last_tutor_signal_kind: str = ""
    last_tutor_signal_source_emotion: str = ""
    last_tutor_signal_strength: float = 0.0
    last_tutor_signal_age_sec: float = 0.0


@dataclass(slots=True)
class ZeusTrainingSignal:
    timestamp: float
    signal_kind: str
    source_emotion: str
    strength: float
    message: str


@dataclass(frozen=True, slots=True)
class EmotionEvidenceFrame:
    timestamp: float
    emotion_scores: Dict[str, float]
    triggered_emotions: Tuple[str, ...]


MICRO_MUSCLE_CHANNELS: Tuple[MicroMuscleChannel, ...] = (
    MicroMuscleChannel("frontalis_medialis_raise", "Frontalis (medial)", "AU1", "Inner brow lift intensity."),
    MicroMuscleChannel("frontalis_lateralis_raise", "Frontalis (lateral)", "AU2", "Outer brow lift intensity."),
    MicroMuscleChannel("corrugator_knit", "Corrugator supercilii", "AU4", "Brow knitting and lowering tension."),
    MicroMuscleChannel("procerus_tension", "Procerus", "AU4", "Bridge-of-nose glabellar contraction."),
    MicroMuscleChannel("levator_palpebrae_open", "Levator palpebrae superioris", "AU5", "Upper eyelid raising / eye opening."),
    MicroMuscleChannel("orbicularis_oculi_tighten", "Orbicularis oculi", "AU7", "Lid tightening / squint component."),
    MicroMuscleChannel("orbicularis_oculi_cheek_raise", "Orbicularis oculi (orbital)", "AU6", "Cheek raise around eyes."),
    MicroMuscleChannel("nasalis_wrinkle", "Nasalis", "AU9", "Nose wrinkling / alar compression proxy."),
    MicroMuscleChannel("levator_labii_superioris_raise", "Levator labii superioris", "AU10", "Upper lip elevation."),
    MicroMuscleChannel("zygomaticus_major_left", "Zygomaticus major (left)", "AU12L", "Left lip-corner pull."),
    MicroMuscleChannel("zygomaticus_major_right", "Zygomaticus major (right)", "AU12R", "Right lip-corner pull."),
    MicroMuscleChannel("risorius_stretch", "Risorius", "AU20", "Horizontal lip stretching."),
    MicroMuscleChannel("buccinator_dimple", "Buccinator / dimpler complex", "AU14", "Cheek compression / dimpler proxy."),
    MicroMuscleChannel("depressor_anguli_oris_left", "Depressor anguli oris (left)", "AU15L", "Left corner depression."),
    MicroMuscleChannel("depressor_anguli_oris_right", "Depressor anguli oris (right)", "AU15R", "Right corner depression."),
    MicroMuscleChannel("depressor_labii_inferioris", "Depressor labii inferioris", "AU16", "Lower lip depression."),
    MicroMuscleChannel("mentalis_raise", "Mentalis", "AU17", "Chin raise / lower lip protrusion."),
    MicroMuscleChannel("orbicularis_oris_press", "Orbicularis oris", "AU23/AU24", "Lip tightening / pressing."),
    MicroMuscleChannel("lip_pucker", "Orbicularis oris (puckering)", "AU18", "Lip protrusion / pucker."),
    MicroMuscleChannel("jaw_drop_relax", "Jaw opening complex", "AU26", "Jaw drop and mouth opening."),
    MicroMuscleChannel("masseter_tension", "Masseter", "AU24 proxy", "Jaw clench tension proxy."),
    MicroMuscleChannel("platysma_tension", "Platysma", "AU20/AU25 proxy", "Lower-face/neck tension proxy."),
    MicroMuscleChannel("blink_rate_proxy", "Orbicularis-levator dynamic", "AU45", "Short-term blink-rate micro signal."),
    MicroMuscleChannel("brow_asymmetry", "Brow asymmetry complex", "Asymmetry", "Left-right brow asymmetry magnitude."),
    MicroMuscleChannel("smile_asymmetry", "Mouth asymmetry complex", "Asymmetry", "Left-right smile asymmetry magnitude."),
    MicroMuscleChannel("upper_lid_tension", "Upper eyelid tension", "AU7 proxy", "Upper lid constriction proxy."),
    MicroMuscleChannel("lower_lid_tension", "Lower eyelid tension", "AU7 proxy", "Lower lid constriction proxy."),
    MicroMuscleChannel("mouth_open_tension", "Jaw-lip tension complex", "AU25/AU26", "Open-mouth tension vs stretch balance."),
    MicroMuscleChannel("chin_tension", "Mentalis-chin complex", "AU17 proxy", "Local chin contraction proxy."),
    MicroMuscleChannel("nasolabial_fold_proxy", "Nasolabial fold complex", "AU6/AU10 proxy", "Nose-to-mouth fold compression proxy."),
)

CHANNEL_KEYS: Tuple[str, ...] = tuple(ch.key for ch in MICRO_MUSCLE_CHANNELS)


def _complete_weights(weights: Mapping[str, float]) -> Dict[str, float]:
    out = {k: 0.0 for k in CHANNEL_KEYS}
    for k, v in weights.items():
        if k not in out:
            raise KeyError(f"Unknown micro-muscle channel in weight map: {k}")
        out[k] = float(v)
    return out


_RAW_EMOTION_PROFILES: Dict[str, Dict[str, object]] = {
    "happiness": {
        "threshold": 0.56,
        "note": "Duchenne-like smile: zygomatic pull + cheek raise, with tension channels relaxed.",
        "weights": {
            "zygomaticus_major_left": 1.00,
            "zygomaticus_major_right": 1.00,
            "orbicularis_oculi_cheek_raise": 0.78,
            "buccinator_dimple": 0.48,
            "risorius_stretch": 0.44,
            "nasolabial_fold_proxy": 0.40,
            "corrugator_knit": -0.46,
            "procerus_tension": -0.34,
            "depressor_anguli_oris_left": -0.58,
            "depressor_anguli_oris_right": -0.58,
            "masseter_tension": -0.22,
            "platysma_tension": -0.20,
            "brow_asymmetry": -0.16,
            "smile_asymmetry": -0.18,
        },
    },
    "sadness": {
        "threshold": 0.58,
        "note": "Corner depression + chin activation with reduced zygomatic pull.",
        "weights": {
            "depressor_anguli_oris_left": 0.96,
            "depressor_anguli_oris_right": 0.96,
            "depressor_labii_inferioris": 0.62,
            "mentalis_raise": 0.66,
            "corrugator_knit": 0.34,
            "blink_rate_proxy": 0.24,
            "zygomaticus_major_left": -0.62,
            "zygomaticus_major_right": -0.62,
            "orbicularis_oculi_cheek_raise": -0.26,
            "jaw_drop_relax": -0.22,
            "risorius_stretch": -0.24,
            "smile_asymmetry": -0.10,
        },
    },
    "anger": {
        "threshold": 0.60,
        "note": "Glabellar tension, jaw clench, lid tightening, lip compression.",
        "weights": {
            "corrugator_knit": 1.00,
            "procerus_tension": 0.88,
            "masseter_tension": 0.76,
            "orbicularis_oris_press": 0.66,
            "upper_lid_tension": 0.60,
            "lower_lid_tension": 0.44,
            "nasalis_wrinkle": 0.36,
            "platysma_tension": 0.24,
            "jaw_drop_relax": -0.46,
            "frontalis_medialis_raise": -0.36,
            "zygomaticus_major_left": -0.40,
            "zygomaticus_major_right": -0.40,
            "orbicularis_oculi_cheek_raise": -0.18,
        },
    },
    "fear": {
        "threshold": 0.68,
        "note": "Wide eyes + raised brows + open jaw with elevated blink volatility.",
        "weights": {
            "frontalis_medialis_raise": 0.78,
            "frontalis_lateralis_raise": 0.64,
            "levator_palpebrae_open": 0.86,
            "jaw_drop_relax": 0.70,
            "mouth_open_tension": 0.46,
            "platysma_tension": 0.34,
            "blink_rate_proxy": 0.56,
            "corrugator_knit": 0.20,
            "orbicularis_oris_press": -0.38,
            "masseter_tension": -0.22,
            "zygomaticus_major_left": -0.26,
            "zygomaticus_major_right": -0.26,
        },
    },
    "disgust": {
        "threshold": 0.58,
        "note": "Nose wrinkle + upper lip raise with moderate brow tightening.",
        "weights": {
            "nasalis_wrinkle": 1.00,
            "levator_labii_superioris_raise": 0.84,
            "corrugator_knit": 0.56,
            "procerus_tension": 0.30,
            "upper_lid_tension": 0.34,
            "lip_pucker": 0.34,
            "jaw_drop_relax": -0.34,
            "zygomaticus_major_left": -0.36,
            "zygomaticus_major_right": -0.36,
            "frontalis_lateralis_raise": -0.20,
            "risorius_stretch": -0.14,
        },
    },
    "contempt": {
        "threshold": 0.55,
        "note": "Asymmetric unilateral mouth pull with mild jaw tension.",
        "weights": {
            "smile_asymmetry": 1.00,
            "brow_asymmetry": 0.62,
            "risorius_stretch": 0.30,
            "masseter_tension": 0.24,
            "zygomaticus_major_left": 0.24,
            "zygomaticus_major_right": 0.24,
            "orbicularis_oculi_cheek_raise": -0.20,
            "frontalis_medialis_raise": -0.24,
            "depressor_anguli_oris_left": -0.14,
            "depressor_anguli_oris_right": -0.14,
        },
    },
    "concentration": {
        "threshold": 0.60,
        "note": "Sustained corrugator + lid tension + jaw/lip bracing.",
        "weights": {
            "corrugator_knit": 0.58,
            "upper_lid_tension": 0.48,
            "lower_lid_tension": 0.48,
            "orbicularis_oris_press": 0.48,
            "masseter_tension": 0.46,
            "chin_tension": 0.34,
            "jaw_drop_relax": -0.62,
            "zygomaticus_major_left": -0.44,
            "zygomaticus_major_right": -0.44,
            "levator_palpebrae_open": -0.22,
            "blink_rate_proxy": -0.34,
            "smile_asymmetry": -0.18,
        },
    },
    "confusion": {
        "threshold": 0.50,
        "note": "Asymmetry + mixed frontalis/corrugator signals and elevated blinks.",
        "weights": {
            "brow_asymmetry": 0.92,
            "frontalis_medialis_raise": 0.36,
            "corrugator_knit": 0.46,
            "blink_rate_proxy": 0.36,
            "smile_asymmetry": 0.44,
            "jaw_drop_relax": 0.20,
            "zygomaticus_major_left": -0.24,
            "zygomaticus_major_right": -0.24,
            "orbicularis_oculi_cheek_raise": -0.20,
            "masseter_tension": -0.18,
        },
    },
    "stuck": {
        "threshold": 0.48,
        "note": "Tutoring stuck state: raised-brow freeze or effort-lock with low positive-affect channels.",
        "weights": {
            "frontalis_medialis_raise": 1.00,
            "frontalis_lateralis_raise": 0.86,
            "levator_palpebrae_open": 0.92,
            "jaw_drop_relax": 0.62,
            "mouth_open_tension": 0.42,
            "corrugator_knit": 0.26,
            "masseter_tension": 0.18,
            "orbicularis_oris_press": 0.16,
            "chin_tension": 0.18,
            "blink_rate_proxy": 0.22,
            "brow_asymmetry": 0.16,
            "zygomaticus_major_left": -0.24,
            "zygomaticus_major_right": -0.24,
            "orbicularis_oculi_cheek_raise": -0.18,
            "risorius_stretch": -0.10,
        },
    },
    "neutral_relaxed": {
        "threshold": 0.63,
        "note": "Low-tension baseline state; major stress channels remain relaxed.",
        "weights": {
            "corrugator_knit": -0.62,
            "procerus_tension": -0.42,
            "masseter_tension": -0.54,
            "orbicularis_oris_press": -0.42,
            "mouth_open_tension": -0.34,
            "platysma_tension": -0.34,
            "brow_asymmetry": -0.24,
            "smile_asymmetry": -0.20,
            "blink_rate_proxy": -0.22,
            "upper_lid_tension": -0.28,
            "lower_lid_tension": -0.28,
            "jaw_drop_relax": 0.20,
            "orbicularis_oculi_cheek_raise": 0.14,
        },
    },
}

EMOTION_PROFILES: Dict[str, EmotionProfile] = {
    emotion: EmotionProfile(
        threshold=float(cfg["threshold"]),
        note=str(cfg.get("note", "")),
        weights=_complete_weights(cfg["weights"]),  # type: ignore[arg-type]
    )
    for emotion, cfg in _RAW_EMOTION_PROFILES.items()
}

ZEUS_SIGNAL_MAP: Dict[str, Tuple[str, str]] = {
    "happiness": (
        "positive_signal",
        "Learner shows positive affect. Keep strategy and reinforce progress.",
    ),
    "confusion": (
        "need_clarity",
        "Learner confusion detected. Clarify instructions or provide simpler examples.",
    ),
    "stuck": (
        "need_easier_session",
        "Learner appears stuck. Reduce difficulty and increase scaffolding.",
    ),
}

EMOTION_SIGNAL_STABILITY_OVERRIDES: Dict[str, Dict[str, float]] = {
    "stuck": {
        "persistence_sec": 0.45,
        "min_frames": 3,
    },
}


class AdaptiveBaseline:
    """Per-channel baseline with warm-up and slow adaptation."""

    def __init__(
        self,
        channel_keys: Sequence[str],
        warmup_frames: int = 45,
        alpha: float = 0.02,
        std_floor: float = 1e-3,
    ) -> None:
        self._keys = tuple(str(k) for k in channel_keys)
        self._warmup_frames = max(5, int(warmup_frames))
        self._alpha = float(alpha)
        self._std_floor = float(std_floor)
        self._frame_count = 0
        self.mean: Dict[str, float] = {k: 0.0 for k in self._keys}
        self.var: Dict[str, float] = {k: 1e-2 for k in self._keys}

    @property
    def ready(self) -> bool:
        return self._frame_count >= self._warmup_frames

    def centered(self, channels: Mapping[str, float]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k in self._keys:
            x = float(channels.get(k, 0.0))
            mu = float(self.mean.get(k, 0.0))
            std = max(self._std_floor, math.sqrt(max(0.0, float(self.var.get(k, 1e-2)))))
            z = (x - mu) / std
            out[k] = _clamp(z / 3.0, -1.0, 1.0)
        return out

    def update(self, channels: Mapping[str, float], freeze: bool = False) -> None:
        self._frame_count += 1
        if self._frame_count <= self._warmup_frames:
            alpha = 1.0 / float(self._frame_count)
        elif freeze:
            return
        else:
            alpha = self._alpha
        for k in self._keys:
            x = float(channels.get(k, 0.0))
            mu = float(self.mean.get(k, 0.0))
            diff = x - mu
            mu_new = mu + alpha * diff
            var_old = float(self.var.get(k, 1e-2))
            var_new = (1.0 - alpha) * var_old + alpha * (diff * diff)
            self.mean[k] = float(mu_new)
            self.var[k] = float(max(self._std_floor * self._std_floor, var_new))


class LyssaFaceMeshEmotionEngine:
    """
    Standalone Face Mesh micro-expression analyzer.
    Not wired to Thronglet or The God Hand.
    """

    def __init__(
        self,
        warmup_frames: int = 45,
        smoothing_window: int = 13,
        freeze_baseline_gate: float = 0.38,
        zeus_signal_cooldown_sec: float = 4.0,
        stable_dominant_hold_sec: float = 0.55,
        stable_dominant_margin: float = 0.04,
        signal_persistence_window_sec: float = 2.0,
        signal_persistence_sec: float = 1.1,
        signal_min_frames: int = 6,
        min_detection_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        if mp is None:
            raise ImportError("mediapipe is required for LyssaFaceMeshEmotionEngine")
        if _MP_FACE_MESH_API is None:
            raise ImportError(_MEDIAPIPE_FACE_MESH_IMPORT_ERROR)
        self._mp_face_mesh = _MP_FACE_MESH_API
        self.face_mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=float(min_detection_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self.baseline = AdaptiveBaseline(CHANNEL_KEYS, warmup_frames=warmup_frames)
        self.freeze_baseline_gate = float(freeze_baseline_gate)
        self._score_history: Deque[Dict[str, float]] = deque(maxlen=max(1, int(smoothing_window)))
        self._emotion_evidence_history: Deque[EmotionEvidenceFrame] = deque(maxlen=max(12, int(round(signal_persistence_window_sec * 24.0))))
        self._eye_open_history: Deque[float] = deque(maxlen=30)
        self._blink_event_times: Deque[float] = deque(maxlen=120)
        self._blink_active = False
        self.training_session_active = False
        self.zeus_signal_cooldown_sec = float(max(0.1, zeus_signal_cooldown_sec))
        self.stable_dominant_hold_sec = float(max(0.0, stable_dominant_hold_sec))
        self.stable_dominant_margin = float(max(0.0, stable_dominant_margin))
        self.signal_persistence_window_sec = float(max(0.3, signal_persistence_window_sec))
        self.signal_persistence_sec = float(max(0.2, signal_persistence_sec))
        self.signal_min_frames = max(2, int(signal_min_frames))
        self._emotion_signal_stability_overrides = {
            str(emotion): {
                "persistence_sec": float(max(0.2, cfg.get("persistence_sec", self.signal_persistence_sec))),
                "min_frames": int(max(2, int(cfg.get("min_frames", self.signal_min_frames)))),
            }
            for emotion, cfg in EMOTION_SIGNAL_STABILITY_OVERRIDES.items()
        }
        self._last_zeus_signal_ts: Dict[str, float] = {}
        self._zeus_signal_callback: Optional[Callable[[ZeusTrainingSignal], None]] = None
        self._stable_dominant_emotion = "calibrating"
        self._pending_dominant_emotion = ""
        self._pending_dominant_since_ts = 0.0
        self._last_emitted_signal: Optional[ZeusTrainingSignal] = None
        self._last_emitted_signal_ts = 0.0
        self._display_signal_hold_sec = 3.0

    def close(self) -> None:
        self.face_mesh.close()

    def start_training_session(self) -> None:
        self.training_session_active = True

    def stop_training_session(self) -> None:
        self.training_session_active = False

    def set_zeus_signal_callback(self, callback: Optional[Callable[[ZeusTrainingSignal], None]]) -> None:
        self._zeus_signal_callback = callback

    def process_frame(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> Optional[LyssaEmotionFrame]:
        if cv2 is None:
            raise ImportError("opencv-python is required to process raw frames")
        ts = float(time.time() if timestamp is None else timestamp)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        out = self.face_mesh.process(rgb)
        if not out.multi_face_landmarks:
            return None
        points = tuple((lm.x, lm.y, lm.z) for lm in out.multi_face_landmarks[0].landmark)
        channels_raw = self._extract_raw_channels(points, ts)
        channels_delta = self.baseline.centered(channels_raw)
        baseline_ready = self.baseline.ready
        if baseline_ready:
            energy = _mean([abs(v) for v in channels_delta.values()])
            freeze_baseline = energy >= self.freeze_baseline_gate
        else:
            freeze_baseline = False
        self.baseline.update(channels_raw, freeze=freeze_baseline)

        if not baseline_ready:
            scores = {emotion: 0.0 for emotion in EMOTION_PROFILES}
            triggered: List[str] = []
            dominant = "calibrating"
            zeus_signals: List[ZeusTrainingSignal] = []
            self._score_history.clear()
            self._emotion_evidence_history.clear()
            self._stable_dominant_emotion = "calibrating"
            self._pending_dominant_emotion = ""
            self._pending_dominant_since_ts = 0.0
            self._last_emitted_signal = None
            self._last_emitted_signal_ts = 0.0
        else:
            instant_scores = self._score_emotions(channels_delta)
            self._score_history.append(instant_scores)
            scores = self._smoothed_scores()
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            triggered = [emotion for emotion, value in ranked if value >= EMOTION_PROFILES[emotion].threshold]
            self._append_emotion_evidence(ts, scores, triggered)
            dominant = self._stabilize_dominant_emotion(ts, scores, ranked, triggered)
            zeus_signals = self._emit_zeus_signals(ts, scores, triggered)

        last_signal_kind = ""
        last_signal_source_emotion = ""
        last_signal_strength = 0.0
        last_signal_age_sec = 0.0
        if self._last_emitted_signal is not None:
            age = max(0.0, float(ts) - float(self._last_emitted_signal_ts))
            if age <= self._display_signal_hold_sec:
                last_signal_kind = str(self._last_emitted_signal.signal_kind)
                last_signal_source_emotion = str(self._last_emitted_signal.source_emotion)
                last_signal_strength = float(self._last_emitted_signal.strength)
                last_signal_age_sec = age

        return LyssaEmotionFrame(
            timestamp=ts,
            channels_raw=channels_raw,
            channels_delta=channels_delta,
            emotion_scores=scores,
            triggered_emotions=triggered,
            dominant_emotion=dominant,
            baseline_ready=baseline_ready,
            zeus_signals=zeus_signals,
            face_landmarks=points,
            last_tutor_signal_kind=last_signal_kind,
            last_tutor_signal_source_emotion=last_signal_source_emotion,
            last_tutor_signal_strength=last_signal_strength,
            last_tutor_signal_age_sec=last_signal_age_sec,
        )

    def _emit_zeus_signals(
        self,
        ts: float,
        emotion_scores: Mapping[str, float],
        triggered_emotions: Sequence[str],
    ) -> List[ZeusTrainingSignal]:
        if not self.training_session_active:
            return []
        triggered = set(str(e) for e in triggered_emotions)
        out: List[ZeusTrainingSignal] = []
        for emotion, (signal_kind, msg) in ZEUS_SIGNAL_MAP.items():
            score = float(emotion_scores.get(emotion, 0.0))
            threshold = float(EMOTION_PROFILES[emotion].threshold)
            if score < threshold or emotion not in triggered:
                continue
            if not self._emotion_signal_is_stable(emotion=emotion, threshold=threshold, ts=ts):
                continue
            last_ts = float(self._last_zeus_signal_ts.get(signal_kind, -1e9))
            if (ts - last_ts) < self.zeus_signal_cooldown_sec:
                continue
            sig = ZeusTrainingSignal(
                timestamp=float(ts),
                signal_kind=signal_kind,
                source_emotion=str(emotion),
                strength=score,
                message=msg,
            )
            out.append(sig)
            self._last_zeus_signal_ts[signal_kind] = float(ts)
            self._last_emitted_signal = sig
            self._last_emitted_signal_ts = float(ts)
            if self._zeus_signal_callback is not None:
                self._zeus_signal_callback(sig)
        return out

    def _append_emotion_evidence(
        self,
        ts: float,
        emotion_scores: Mapping[str, float],
        triggered_emotions: Sequence[str],
    ) -> None:
        self._emotion_evidence_history.append(
            EmotionEvidenceFrame(
                timestamp=float(ts),
                emotion_scores={str(k): float(v) for k, v in emotion_scores.items()},
                triggered_emotions=tuple(str(emotion) for emotion in triggered_emotions),
            )
        )

    def _stabilize_dominant_emotion(
        self,
        ts: float,
        emotion_scores: Mapping[str, float],
        ranked_scores: Sequence[Tuple[str, float]],
        triggered_emotions: Sequence[str],
    ) -> str:
        if not ranked_scores:
            self._stable_dominant_emotion = "calibrating"
            self._pending_dominant_emotion = ""
            self._pending_dominant_since_ts = 0.0
            return self._stable_dominant_emotion

        candidate = str(triggered_emotions[0] if triggered_emotions else ranked_scores[0][0])
        stable = str(self._stable_dominant_emotion or "calibrating")
        if stable == "calibrating" or stable not in emotion_scores:
            self._stable_dominant_emotion = candidate
            self._pending_dominant_emotion = ""
            self._pending_dominant_since_ts = 0.0
            return self._stable_dominant_emotion

        if candidate == stable:
            self._pending_dominant_emotion = ""
            self._pending_dominant_since_ts = 0.0
            return stable

        stable_score = float(emotion_scores.get(stable, 0.0))
        candidate_score = float(emotion_scores.get(candidate, 0.0))
        stable_is_triggered = stable in triggered_emotions
        candidate_is_triggered = candidate in triggered_emotions
        switch_ready = (
            (candidate_is_triggered and not stable_is_triggered)
            or (candidate_score >= (stable_score + self.stable_dominant_margin))
        )
        if not switch_ready:
            self._pending_dominant_emotion = ""
            self._pending_dominant_since_ts = 0.0
            return stable

        if self._pending_dominant_emotion != candidate:
            self._pending_dominant_emotion = candidate
            self._pending_dominant_since_ts = float(ts)
            return stable

        if (float(ts) - float(self._pending_dominant_since_ts)) >= self.stable_dominant_hold_sec:
            self._stable_dominant_emotion = candidate
            self._pending_dominant_emotion = ""
            self._pending_dominant_since_ts = 0.0
        return self._stable_dominant_emotion

    def _emotion_signal_is_stable(self, emotion: str, threshold: float, ts: float) -> bool:
        cfg = dict(self._emotion_signal_stability_overrides.get(str(emotion), {}) or {})
        required_min_frames = int(max(2, int(cfg.get("min_frames", self.signal_min_frames))))
        required_persistence_sec = float(max(0.2, float(cfg.get("persistence_sec", self.signal_persistence_sec))))
        recent_frames = [
            frame
            for frame in self._emotion_evidence_history
            if (float(ts) - float(frame.timestamp)) <= self.signal_persistence_window_sec
        ]
        if len(recent_frames) < required_min_frames:
            return False

        consecutive_count = 0
        streak_start_ts = 0.0
        for frame in reversed(recent_frames):
            score = float(frame.emotion_scores.get(emotion, 0.0))
            if score >= threshold and emotion in frame.triggered_emotions:
                consecutive_count += 1
                streak_start_ts = float(frame.timestamp)
                continue
            break

        if consecutive_count < required_min_frames:
            return False
        return (float(ts) - streak_start_ts) >= required_persistence_sec

    def _score_emotions(self, channels_delta: Mapping[str, float]) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for emotion, profile in EMOTION_PROFILES.items():
            scores[emotion] = self._weighted_match(channels_delta, profile.weights)
        return scores

    @staticmethod
    def _weighted_match(channels_delta: Mapping[str, float], weights: Mapping[str, float]) -> float:
        """
        Positive weight means this micro-muscle should intensify.
        Negative weight means this micro-muscle should relax.
        """
        numer = 0.0
        denom = 0.0
        for k, w_raw in weights.items():
            w = float(w_raw)
            if abs(w) <= 1e-12:
                continue
            denom += abs(w)
            v = float(channels_delta.get(k, 0.0))
            if w >= 0.0:
                numer += abs(w) * _clamp(v, 0.0, 1.0)
            else:
                numer += abs(w) * _clamp(-v, 0.0, 1.0)
        if denom <= 1e-9:
            return 0.0
        return _clamp(numer / denom, 0.0, 1.0)

    def _smoothed_scores(self) -> Dict[str, float]:
        if not self._score_history:
            return {emotion: 0.0 for emotion in EMOTION_PROFILES}
        out: Dict[str, float] = {}
        for emotion in EMOTION_PROFILES:
            out[emotion] = _mean([float(scores.get(emotion, 0.0)) for scores in self._score_history])
        return out

    def _extract_raw_channels(self, points: Sequence[Tuple[float, float, float]], ts: float) -> Dict[str, float]:
        p = points
        eye_span = _dist3(p[33], p[263])
        face_height = _dist3(p[10], p[152])
        norm = max(1e-6, 0.5 * (eye_span + face_height))

        def nd(i: int, j: int) -> float:
            return _dist3(p[i], p[j]) / norm

        brow_inner_gap_l = (p[159][1] - p[70][1]) / norm
        brow_inner_gap_r = (p[386][1] - p[300][1]) / norm
        brow_outer_gap_l = (p[159][1] - p[46][1]) / norm
        brow_outer_gap_r = (p[386][1] - p[276][1]) / norm
        eye_open_l = nd(159, 145)
        eye_open_r = nd(386, 374)
        eye_open = 0.5 * (eye_open_l + eye_open_r)
        blink_proxy = self._update_blink_proxy(eye_open, ts)

        inner_brow_mid = np.asarray([(p[70][0] + p[300][0]) * 0.5, (p[70][1] + p[300][1]) * 0.5, (p[70][2] + p[300][2]) * 0.5], dtype=np.float64)
        nose_tip = np.asarray(p[1], dtype=np.float64)
        procerus = -float(np.linalg.norm(inner_brow_mid - nose_tip) / norm)

        mouth_open = nd(13, 14)
        mouth_width = nd(61, 291)
        jaw_width = nd(172, 397)
        chin_to_lower = nd(152, 14)
        smile_dist_l = nd(61, 33)
        smile_dist_r = nd(291, 263)

        corrugator = -nd(70, 300) - 0.40 * _mean([brow_inner_gap_l, brow_inner_gap_r])
        orbicularis_cheek = -0.5 * (nd(145, 205) + nd(374, 425))
        nasalis = -0.5 * (nd(98, 61) + nd(327, 291))
        levator_labii = -nd(1, 13)
        buccinator = -0.5 * (nd(61, 205) + nd(291, 425))
        dao_left = -((p[152][1] - p[61][1]) / norm)
        dao_right = -((p[152][1] - p[291][1]) / norm)
        dli = -((p[152][1] - p[14][1]) / norm)
        mentalis = -chin_to_lower
        orbicularis_oris_press = -mouth_open
        pucker = -mouth_width - 0.35 * mouth_open
        platysma = -0.5 * (nd(61, 172) + nd(291, 397))
        brow_asym = abs(brow_inner_gap_l - brow_inner_gap_r) + abs(brow_outer_gap_l - brow_outer_gap_r)
        smile_asym = abs(smile_dist_l - smile_dist_r)
        upper_lid_tension = -eye_open
        lower_lid_tension = -0.5 * (nd(145, 159) + nd(374, 386))
        mouth_open_tension = mouth_open - 0.25 * mouth_width
        chin_tension = -chin_to_lower - 0.25 * ((p[152][1] - p[14][1]) / norm)
        nasolabial = -0.5 * (nd(129, 61) + nd(358, 291))

        return {
            "frontalis_medialis_raise": _mean([brow_inner_gap_l, brow_inner_gap_r]),
            "frontalis_lateralis_raise": _mean([brow_outer_gap_l, brow_outer_gap_r]),
            "corrugator_knit": corrugator,
            "procerus_tension": procerus,
            "levator_palpebrae_open": eye_open,
            "orbicularis_oculi_tighten": -eye_open,
            "orbicularis_oculi_cheek_raise": orbicularis_cheek,
            "nasalis_wrinkle": nasalis,
            "levator_labii_superioris_raise": levator_labii,
            "zygomaticus_major_left": -smile_dist_l,
            "zygomaticus_major_right": -smile_dist_r,
            "risorius_stretch": mouth_width,
            "buccinator_dimple": buccinator,
            "depressor_anguli_oris_left": dao_left,
            "depressor_anguli_oris_right": dao_right,
            "depressor_labii_inferioris": dli,
            "mentalis_raise": mentalis,
            "orbicularis_oris_press": orbicularis_oris_press,
            "lip_pucker": pucker,
            "jaw_drop_relax": mouth_open,
            "masseter_tension": -jaw_width,
            "platysma_tension": platysma,
            "blink_rate_proxy": blink_proxy,
            "brow_asymmetry": brow_asym,
            "smile_asymmetry": smile_asym,
            "upper_lid_tension": upper_lid_tension,
            "lower_lid_tension": lower_lid_tension,
            "mouth_open_tension": mouth_open_tension,
            "chin_tension": chin_tension,
            "nasolabial_fold_proxy": nasolabial,
        }

    def _update_blink_proxy(self, eye_open: float, ts: float) -> float:
        self._eye_open_history.append(float(eye_open))
        if len(self._eye_open_history) < 8:
            return 0.0
        med = float(np.median(np.asarray(self._eye_open_history, dtype=np.float64)))
        down_threshold = 0.62 * med
        up_threshold = 0.78 * med
        if not self._blink_active and eye_open < down_threshold:
            self._blink_active = True
            self._blink_event_times.append(float(ts))
        elif self._blink_active and eye_open > up_threshold:
            self._blink_active = False

        while self._blink_event_times and (ts - float(self._blink_event_times[0])) > 3.0:
            self._blink_event_times.popleft()
        blink_rate_hz = float(len(self._blink_event_times) / 3.0)
        return _clamp(blink_rate_hz / 1.2, 0.0, 1.0)

    @staticmethod
    def export_weight_matrix() -> Dict[str, Dict[str, float]]:
        return {emotion: dict(profile.weights) for emotion, profile in EMOTION_PROFILES.items()}

    @staticmethod
    def export_channel_catalog() -> List[Dict[str, str]]:
        return [
            {
                "key": ch.key,
                "anatomical_group": ch.anatomical_group,
                "facs_au": ch.facs_au,
                "description": ch.description,
            }
            for ch in MICRO_MUSCLE_CHANNELS
        ]


def _normalized_to_pixel(x: float, y: float, width: int, height: int) -> Tuple[int, int]:
    px = min(width - 1, max(0, int(round(float(x) * max(0, width - 1)))))
    py = min(height - 1, max(0, int(round(float(y) * max(0, height - 1)))))
    return px, py


def _draw_face_mesh(canvas: np.ndarray, face_landmarks: Sequence[Tuple[float, float, float]]) -> np.ndarray:
    if cv2 is None or not face_landmarks:
        return canvas
    height, width = canvas.shape[:2]
    points_px = [_normalized_to_pixel(x, y, width, height) for x, y, _ in face_landmarks]
    overlay = canvas.copy()

    # Draw directly from the normalized landmarks so the webcam frame is only processed once.
    for start_idx, end_idx in _FACE_MESH_TESSELATION:
        cv2.line(overlay, points_px[start_idx], points_px[end_idx], (255, 196, 126), 1, cv2.LINE_AA)
    for start_idx, end_idx in _FACE_MESH_CONTOURS:
        cv2.line(overlay, points_px[start_idx], points_px[end_idx], (255, 230, 190), 1, cv2.LINE_AA)
    for start_idx, end_idx in _FACE_MESH_IRISES:
        cv2.line(overlay, points_px[start_idx], points_px[end_idx], (255, 255, 255), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0.0, dst=canvas)
    return canvas


def annotate_frame(frame_bgr: np.ndarray, result: LyssaEmotionFrame) -> np.ndarray:
    if cv2 is None:
        return frame_bgr
    canvas = frame_bgr.copy()
    canvas = _draw_face_mesh(canvas, result.face_landmarks)
    color = (0, 235, 235) if result.baseline_ready else (90, 160, 255)
    cv2.putText(
        canvas,
        "LYSSA tutoring mode",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    y = 56
    baseline_text = "Baseline: ready" if result.baseline_ready else "Baseline: calibrating"
    cv2.putText(canvas, baseline_text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)
    y += 20

    current_emotion = str(result.dominant_emotion or "unknown")
    current_score = float(result.emotion_scores.get(current_emotion, 0.0)) if current_emotion in result.emotion_scores else 0.0
    emotion_color = (30, 220, 120) if current_emotion in result.triggered_emotions else (230, 230, 230)
    cv2.putText(
        canvas,
        f"Current emotion: {current_emotion} ({current_score:.2f})",
        (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        emotion_color,
        1,
        cv2.LINE_AA,
    )
    y += 22

    if result.last_tutor_signal_kind:
        signal_color = (80, 245, 180) if result.last_tutor_signal_age_sec <= 0.65 else (180, 235, 210)
        signal_text = (
            f"Stable signal: {result.last_tutor_signal_kind}"
            f" <- {result.last_tutor_signal_source_emotion}"
            f" ({result.last_tutor_signal_strength:.2f})"
        )
        cv2.putText(canvas, signal_text, (12, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, signal_color, 2, cv2.LINE_AA)
    elif result.baseline_ready:
        cv2.putText(canvas, "Stable signal: none", (12, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)
    return canvas


def run_webcam_demo(camera_index: int = 0, show_window: bool = True) -> None:
    if cv2 is None:
        raise ImportError("opencv-python is required for webcam demo")
    engine = LyssaFaceMeshEmotionEngine()
    engine.start_training_session()
    engine.set_zeus_signal_callback(
        lambda s: print(
            json.dumps(
                {
                    "ts": s.timestamp,
                    "signal_kind": s.signal_kind,
                    "source_emotion": s.source_emotion,
                    "strength": round(float(s.strength), 4),
                    "message": s.message,
                }
            )
        )
    )
    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        engine.close()
        raise RuntimeError(f"Could not open webcam index {camera_index}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = engine.process_frame(frame)
            if result is None:
                display = frame
            else:
                display = annotate_frame(frame, result)
            if show_window:
                cv2.imshow("LYSSA Face-Mesh Tutor Signal Engine", display)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cap.release()
        engine.close()
        if show_window:
            cv2.destroyAllWindows()


def _cli() -> None:
    parser = argparse.ArgumentParser(description="LYSSA Face Mesh tutoring-signal analyzer")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index for demo mode")
    parser.add_argument("--no-view", action="store_true", help="Process webcam stream without opening GUI window")
    parser.add_argument("--print-weights", action="store_true", help="Print full emotion->micro-muscle weight matrix as JSON")
    parser.add_argument("--print-channels", action="store_true", help="Print anatomical micro-muscle channel catalog as JSON")
    args = parser.parse_args()

    if args.print_channels:
        print(json.dumps(LyssaFaceMeshEmotionEngine.export_channel_catalog(), indent=2))
        return
    if args.print_weights:
        print(json.dumps(LyssaFaceMeshEmotionEngine.export_weight_matrix(), indent=2))
        return
    run_webcam_demo(camera_index=int(args.camera), show_window=not bool(args.no_view))


if __name__ == "__main__":
    _cli()
