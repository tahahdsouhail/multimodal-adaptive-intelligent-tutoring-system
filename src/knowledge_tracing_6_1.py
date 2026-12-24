from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _safe_id(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return "default"
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s)[:64]


@dataclass
class ConceptTraceState:
    concept_id: str
    p_init: float = 0.25
    p_mastery: float = 0.25
    uncertainty: float = 0.75
    # Legacy field kept for compatibility with existing dashboards/exports.
    # In BKT mode this mirrors p_transit.
    forget_rate: float = 0.12
    p_guess: float = 0.20
    p_slip: float = 0.10
    p_transit: float = 0.12
    last_seen_step: int = 0
    last_seen_ts: float = 0.0
    exposures: int = 0
    assessments: int = 0
    avg_score: float = 0.0
    last_score: Optional[float] = None
    # Online Bayesian parameter fitting state (Beta priors/posteriors).
    init_alpha: float = 2.5
    init_beta: float = 7.5
    guess_alpha: float = 2.0
    guess_beta: float = 8.0
    slip_alpha: float = 1.0
    slip_beta: float = 9.0
    transit_alpha: float = 1.2
    transit_beta: float = 8.8


class KnowledgeTracer61:
    """
    Bayesian Knowledge Tracing (BKT) per concept.

    Core equations (classic BKT):
    - Prior mastery: L_t
    - If response is correct:
      P(L_t | correct) =
        L_t (1 - S) / [L_t (1 - S) + (1 - L_t) G]
    - If response is incorrect:
      P(L_t | incorrect) =
        L_t S / [L_t S + (1 - L_t) (1 - G)]
    - Learning transition:
      L_{t+1} = P(L_t | obs) + (1 - P(L_t | obs)) T

    Where:
    - S = slip probability
    - G = guess probability
    - T = transition (learn) probability
    """

    def __init__(self, *, base_dir: str = "profiles", profile_id: str = "default"):
        self.base_dir = str(base_dir or "profiles")
        self.profile_id = _safe_id(profile_id)
        self.default_p_init = _clamp(float(os.environ.get("ZEUS_BKT_P_INIT", "0.25")), 0.01, 0.99)
        self.default_p_guess = _clamp(float(os.environ.get("ZEUS_BKT_P_GUESS", "0.20")), 0.01, 0.49)
        self.default_p_slip = _clamp(float(os.environ.get("ZEUS_BKT_P_SLIP", "0.10")), 0.01, 0.49)
        self.default_p_transit = _clamp(float(os.environ.get("ZEUS_BKT_P_TRANSIT", "0.12")), 0.01, 0.50)
        self.online_fit_enabled = os.environ.get("ZEUS_BKT_ONLINE_FIT", "1").strip().lower() not in {"0", "off", "false", "no"}
        self.online_fit_transit = os.environ.get("ZEUS_BKT_ONLINE_FIT_TRANSIT", "1").strip().lower() not in {"0", "off", "false", "no"}
        self.online_fit_prior_strength = _clamp(float(os.environ.get("ZEUS_BKT_ONLINE_PRIOR_STRENGTH", "10.0")), 2.0, 200.0)
        self.online_fit_transit_gain = _clamp(float(os.environ.get("ZEUS_BKT_ONLINE_TRANSIT_GAIN", "0.25")), 0.0, 1.0)
        self.states: Dict[str, ConceptTraceState] = {}
        self.total_updates: int = 0
        self._dirty_updates: int = 0
        self._load()

    def _beta_from_mean(self, mean: float, strength: float) -> Dict[str, float]:
        m = _clamp(float(mean), 1e-4, 1.0 - 1e-4)
        s = max(2.0, float(strength))
        return {"alpha": float(m * s), "beta": float((1.0 - m) * s)}

    def _beta_mean(self, alpha: float, beta: float, lo: float, hi: float) -> float:
        a = max(1e-6, float(alpha))
        b = max(1e-6, float(beta))
        return _clamp(a / max(1e-9, a + b), lo, hi)

    def _path(self) -> str:
        os.makedirs(self.base_dir, exist_ok=True)
        return os.path.join(self.base_dir, f"{self.profile_id}.knowledge_trace_6_1.json")

    def set_profile_id(self, profile_id: str) -> None:
        pid = _safe_id(profile_id)
        if pid == self.profile_id:
            return
        self.save()
        self.profile_id = pid
        self.states = {}
        self.total_updates = 0
        self._dirty_updates = 0
        self._load()

    def _load(self) -> None:
        path = self._path()
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            rows = list((data or {}).get("states") or [])
            out: Dict[str, ConceptTraceState] = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                cid = str(row.get("concept_id") or "").strip()
                if not cid:
                    continue
                p_mastery = _clamp(float(row.get("p_mastery", self.default_p_init)), 0.0, 1.0)
                p_guess = _clamp(float(row.get("p_guess", self.default_p_guess)), 0.01, 0.49)
                p_slip = _clamp(float(row.get("p_slip", self.default_p_slip)), 0.01, 0.49)
                if "p_transit" in row:
                    p_transit = _clamp(float(row.get("p_transit", self.default_p_transit)), 0.01, 0.50)
                else:
                    # If loading legacy heuristic snapshots, do not reuse old
                    # forget_rate as transition rate; keep BKT defaults.
                    p_transit = self.default_p_transit
                unc = row.get("uncertainty")
                if unc is None:
                    unc_val = self._uncertainty_from_mastery(p_mastery)
                else:
                    unc_val = _clamp(float(unc), 0.02, 0.99)
                p_init = _clamp(float(row.get("p_init", self.default_p_init)), 0.01, 0.99)
                init_beta = self._beta_from_mean(p_init, self.online_fit_prior_strength)
                guess_beta = self._beta_from_mean(p_guess, self.online_fit_prior_strength)
                slip_beta = self._beta_from_mean(p_slip, self.online_fit_prior_strength)
                transit_beta = self._beta_from_mean(p_transit, self.online_fit_prior_strength)
                out[cid] = ConceptTraceState(
                    concept_id=cid,
                    p_init=p_init,
                    p_mastery=p_mastery,
                    uncertainty=unc_val,
                    forget_rate=float(p_transit),
                    p_guess=p_guess,
                    p_slip=p_slip,
                    p_transit=p_transit,
                    last_seen_step=int(row.get("last_seen_step", 0) or 0),
                    last_seen_ts=float(row.get("last_seen_ts", 0.0) or 0.0),
                    exposures=int(row.get("exposures", 0) or 0),
                    assessments=int(row.get("assessments", 0) or 0),
                    avg_score=_clamp(float(row.get("avg_score", 0.0)), 0.0, 1.0),
                    last_score=(None if row.get("last_score") is None else _clamp(float(row.get("last_score", 0.0)), 0.0, 1.0)),
                    init_alpha=float(row.get("init_alpha", init_beta["alpha"])),
                    init_beta=float(row.get("init_beta", init_beta["beta"])),
                    guess_alpha=float(row.get("guess_alpha", guess_beta["alpha"])),
                    guess_beta=float(row.get("guess_beta", guess_beta["beta"])),
                    slip_alpha=float(row.get("slip_alpha", slip_beta["alpha"])),
                    slip_beta=float(row.get("slip_beta", slip_beta["beta"])),
                    transit_alpha=float(row.get("transit_alpha", transit_beta["alpha"])),
                    transit_beta=float(row.get("transit_beta", transit_beta["beta"])),
                )
            self.states = out
            self.total_updates = int((data or {}).get("total_updates", 0) or 0)
        except Exception:
            self.states = {}
            self.total_updates = 0

    def _uncertainty_from_mastery(self, p_mastery: float) -> float:
        # Confidence gap from the decision boundary (0.5):
        # uncertainty = 1 - |2p - 1|
        # - 1.0 near p=0.5 (max uncertainty)
        # - 0.0 near p=0 or p=1 (min uncertainty)
        p = _clamp(float(p_mastery), 0.0, 1.0)
        return _clamp(1.0 - abs((2.0 * p) - 1.0), 0.02, 0.99)

    def save(self) -> None:
        path = self._path()
        try:
            for st in self.states.values():
                # Keep legacy field coherent with BKT transition probability.
                st.forget_rate = float(_clamp(st.p_transit, 0.01, 0.50))
                st.uncertainty = float(self._uncertainty_from_mastery(st.p_mastery))
            rows = [asdict(v) for v in self.states.values()]
            rows.sort(key=lambda r: str(r.get("concept_id") or ""))
            data = {
                "version": "knowledge_trace_6_1_bkt",
                "profile_id": self.profile_id,
                "total_updates": int(self.total_updates),
                "updated_at": float(time.time()),
                "states": rows,
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            self._dirty_updates = 0
        except Exception:
            pass

    def _ensure(self, concept_id: str) -> ConceptTraceState:
        cid = str(concept_id or "").strip() or "__global__"
        st = self.states.get(cid)
        if st is None:
            st = ConceptTraceState(
                concept_id=cid,
                p_init=float(self.default_p_init),
                p_mastery=float(self.default_p_init),
                uncertainty=float(self._uncertainty_from_mastery(self.default_p_init)),
                forget_rate=float(self.default_p_transit),
                p_guess=float(self.default_p_guess),
                p_slip=float(self.default_p_slip),
                p_transit=float(self.default_p_transit),
                last_seen_ts=float(time.time()),
            )
            init_beta = self._beta_from_mean(st.p_init, self.online_fit_prior_strength)
            guess_beta = self._beta_from_mean(st.p_guess, self.online_fit_prior_strength)
            slip_beta = self._beta_from_mean(st.p_slip, self.online_fit_prior_strength)
            transit_beta = self._beta_from_mean(st.p_transit, self.online_fit_prior_strength)
            st.init_alpha = float(init_beta["alpha"])
            st.init_beta = float(init_beta["beta"])
            st.guess_alpha = float(guess_beta["alpha"])
            st.guess_beta = float(guess_beta["beta"])
            st.slip_alpha = float(slip_beta["alpha"])
            st.slip_beta = float(slip_beta["beta"])
            st.transit_alpha = float(transit_beta["alpha"])
            st.transit_beta = float(transit_beta["beta"])
            self.states[cid] = st
        return st

    def _effective(self, st: ConceptTraceState, *, step_in_episode: int, now_ts: float) -> Dict[str, float]:
        step_gap = max(0, int(step_in_episode) - int(st.last_seen_step))
        if float(st.last_seen_ts or 0.0) > 0.0:
            min_gap = max(0.0, (float(now_ts) - float(st.last_seen_ts)) / 60.0)
        else:
            min_gap = float(step_gap)
        # Eq II.31-II.32: phi_t(c)=exp(-d_c * tau_time_t(c)), P_eff=phi_t * P_t
        # We use a stable time base in hours when wall-clock is available.
        tau_time = float(max(float(step_gap), float(min_gap) / 60.0))
        decay_rate = _clamp(float(st.forget_rate), 0.0, 2.0)
        phi = float(math.exp(-decay_rate * tau_time))
        p_eff = _clamp(float(phi) * float(st.p_mastery), 0.0, 1.0)
        u_eff = self._uncertainty_from_mastery(p_eff)
        return {
            "p_mastery": float(p_eff),
            "uncertainty": float(u_eff),
            "forget_factor": float(phi),
            "tau_time": float(tau_time),
            "step_gap": float(step_gap),
            "minutes_gap": float(min_gap),
        }

    def _bkt_posteriors(self, prior_mastery: float, p_guess: float, p_slip: float) -> Dict[str, float]:
        l = _clamp(float(prior_mastery), 1e-6, 1.0 - 1e-6)
        g = _clamp(float(p_guess), 1e-6, 1.0 - 1e-6)
        s = _clamp(float(p_slip), 1e-6, 1.0 - 1e-6)

        # P(L|correct)
        num_c = l * (1.0 - s)
        den_c = num_c + (1.0 - l) * g
        post_c = num_c / max(1e-9, den_c)

        # P(L|incorrect)
        num_i = l * s
        den_i = num_i + (1.0 - l) * (1.0 - g)
        post_i = num_i / max(1e-9, den_i)

        return {
            "post_correct": _clamp(post_c, 0.0, 1.0),
            "post_incorrect": _clamp(post_i, 0.0, 1.0),
        }

    def concept_state(
        self,
        concept_id: str,
        *,
        step_in_episode: int = 0,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        now_ts = float(now_ts if now_ts is not None else time.time())
        st = self._ensure(concept_id)
        eff = self._effective(st, step_in_episode=int(step_in_episode), now_ts=now_ts)
        return {
            "concept_id": st.concept_id,
            "p_init": float(_clamp(st.p_init, 0.01, 0.99)),
            "p_mastery": float(eff["p_mastery"]),
            "uncertainty": float(eff["uncertainty"]),
            "forget_rate": float(_clamp(st.p_transit, 0.01, 0.50)),
            "p_guess": float(_clamp(st.p_guess, 0.01, 0.49)),
            "p_slip": float(_clamp(st.p_slip, 0.01, 0.49)),
            "p_transit": float(_clamp(st.p_transit, 0.01, 0.50)),
            "last_seen_step": int(st.last_seen_step),
            "last_seen_ts": float(st.last_seen_ts),
            "exposures": int(st.exposures),
            "assessments": int(st.assessments),
            "avg_score": float(st.avg_score),
            "last_score": (None if st.last_score is None else float(st.last_score)),
            "step_gap": float(eff["step_gap"]),
            "minutes_gap": float(eff["minutes_gap"]),
        }

    def mastery_map(
        self,
        *,
        step_in_episode: int = 0,
        now_ts: Optional[float] = None,
    ) -> Dict[str, float]:
        now_ts = float(now_ts if now_ts is not None else time.time())
        out: Dict[str, float] = {}
        for cid, st in self.states.items():
            eff = self._effective(st, step_in_episode=int(step_in_episode), now_ts=now_ts)
            out[cid] = float(eff["p_mastery"])
        return out

    def observe_turn(
        self,
        *,
        concept_id: str,
        step_in_episode: int,
        rubric_score: Optional[float] = None,
        is_assessment: bool = False,
        reward_total: Optional[float] = None,
        focus_score: Optional[float] = None,
        latency_sec: Optional[float] = None,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        now_ts = float(now_ts if now_ts is not None else time.time())
        step_i = int(max(0, int(step_in_episode)))
        st = self._ensure(concept_id)
        eff = self._effective(st, step_in_episode=step_i, now_ts=now_ts)
        st.p_mastery = float(eff["p_mastery"])
        st.uncertainty = float(eff["uncertainty"])
        st.p_guess = _clamp(float(st.p_guess), 0.01, 0.49)
        st.p_slip = _clamp(float(st.p_slip), 0.01, 0.49)
        st.p_transit = _clamp(float(st.p_transit), 0.01, 0.50)
        st.forget_rate = float(st.p_transit)
        st.p_init = _clamp(float(st.p_init), 0.01, 0.99)
        st.init_alpha = max(1e-6, float(st.init_alpha))
        st.init_beta = max(1e-6, float(st.init_beta))
        st.guess_alpha = max(1e-6, float(st.guess_alpha))
        st.guess_beta = max(1e-6, float(st.guess_beta))
        st.slip_alpha = max(1e-6, float(st.slip_alpha))
        st.slip_beta = max(1e-6, float(st.slip_beta))
        st.transit_alpha = max(1e-6, float(st.transit_alpha))
        st.transit_beta = max(1e-6, float(st.transit_beta))

        if rubric_score is not None:
            q = _clamp(float(rubric_score), 0.0, 1.0)
            prior_mastery = _clamp(float(st.p_mastery), 0.0, 1.0)
            posts = self._bkt_posteriors(prior_mastery, st.p_guess, st.p_slip)
            # Soft-observation BKT: interpolate between correct/incorrect posteriors
            # so continuous rubric scores can still update probabilistically.
            post_obs = (q * float(posts["post_correct"])) + ((1.0 - q) * float(posts["post_incorrect"]))
            post_obs = _clamp(post_obs, 0.0, 1.0)

            if self.online_fit_enabled:
                post_c = _clamp(float(posts["post_correct"]), 0.0, 1.0)
                post_i = _clamp(float(posts["post_incorrect"]), 0.0, 1.0)
                mastered_mass = _clamp(post_obs, 0.0, 1.0)
                unmastered_mass = _clamp(1.0 - mastered_mass, 0.0, 1.0)
                # Fractional expected counts for online Bayesian updates.
                exp_slip = _clamp((1.0 - q) * post_i, 0.0, mastered_mass)
                exp_guess = _clamp(q * (1.0 - post_c), 0.0, unmastered_mass)

                st.slip_alpha += float(exp_slip)
                st.slip_beta += float(max(0.0, mastered_mass - exp_slip))
                st.guess_alpha += float(exp_guess)
                st.guess_beta += float(max(0.0, unmastered_mass - exp_guess))

                st.p_slip = self._beta_mean(st.slip_alpha, st.slip_beta, 0.01, 0.49)
                st.p_guess = self._beta_mean(st.guess_alpha, st.guess_beta, 0.01, 0.49)

                # Keep a per-concept estimate of initial knowledge for tracing.
                st.init_alpha += float(mastered_mass)
                st.init_beta += float(unmastered_mass)
                st.p_init = self._beta_mean(st.init_alpha, st.init_beta, 0.01, 0.99)

                # Conservative online transition adaptation.
                if self.online_fit_transit:
                    p_correct_model = _clamp(
                        (prior_mastery * (1.0 - st.p_slip)) + ((1.0 - prior_mastery) * st.p_guess),
                        0.0,
                        1.0,
                    )
                    transit_signal = float(max(0.0, 1.0 - prior_mastery))
                    err = float(q - p_correct_model)
                    mass = float(abs(err) * transit_signal * self.online_fit_transit_gain)
                    if err >= 0.0:
                        st.transit_alpha += mass
                    else:
                        st.transit_beta += mass
                    st.p_transit = self._beta_mean(st.transit_alpha, st.transit_beta, 0.01, 0.50)
                    st.forget_rate = float(st.p_transit)

            st.p_mastery = post_obs + (1.0 - post_obs) * float(st.p_transit)
            st.p_mastery = _clamp(st.p_mastery, 0.0, 1.0)
            st.assessments = int(st.assessments) + 1
            if st.assessments <= 1:
                st.avg_score = q
            else:
                st.avg_score = float(st.avg_score) + (q - float(st.avg_score)) / float(st.assessments)
            st.last_score = q
            if self.online_fit_enabled:
                # Very slow global drift so new concepts inherit better priors.
                self.default_p_init = _clamp((0.99 * float(self.default_p_init)) + (0.01 * float(st.p_init)), 0.01, 0.99)
                self.default_p_guess = _clamp((0.995 * float(self.default_p_guess)) + (0.005 * float(st.p_guess)), 0.01, 0.49)
                self.default_p_slip = _clamp((0.995 * float(self.default_p_slip)) + (0.005 * float(st.p_slip)), 0.01, 0.49)
                self.default_p_transit = _clamp((0.995 * float(self.default_p_transit)) + (0.005 * float(st.p_transit)), 0.01, 0.50)
        else:
            # No direct correctness observation this turn: do not apply heuristic
            # mastery updates in BKT mode.
            _ = reward_total
            _ = focus_score
            _ = latency_sec

        st.p_mastery = _clamp(float(st.p_mastery), 0.0, 1.0)
        st.uncertainty = self._uncertainty_from_mastery(st.p_mastery)
        st.forget_rate = float(_clamp(st.p_transit, 0.01, 0.50))
        st.last_seen_step = step_i
        st.last_seen_ts = float(now_ts)
        st.exposures = int(st.exposures) + 1

        self.total_updates = int(self.total_updates) + 1
        self._dirty_updates = int(self._dirty_updates) + 1
        if self._dirty_updates >= 4 or rubric_score is not None:
            self.save()
        return self.concept_state(st.concept_id, step_in_episode=step_i, now_ts=now_ts)

    def payload(self, *, max_items: int = 8, step_in_episode: int = 0, now_ts: Optional[float] = None) -> Dict[str, Any]:
        now_ts = float(now_ts if now_ts is not None else time.time())
        rows: List[Dict[str, Any]] = []
        for cid in list(self.states.keys()):
            rows.append(self.concept_state(cid, step_in_episode=step_in_episode, now_ts=now_ts))
        rows.sort(key=lambda r: (float(r.get("uncertainty", 0.0)), -float(r.get("p_mastery", 0.0))), reverse=True)
        return {
            "profile_id": str(self.profile_id),
            "concepts": int(len(self.states)),
            "total_updates": int(self.total_updates),
            "top_uncertain": rows[: max(1, int(max_items))],
        }

    def render_context(self, *, max_items: int = 8, step_in_episode: int = 0, now_ts: Optional[float] = None, max_chars: int = 1200) -> str:
        p = self.payload(max_items=max_items, step_in_episode=step_in_episode, now_ts=now_ts)
        rows = list(p.get("top_uncertain") or [])
        if not rows:
            return "knowledge_trace: empty"
        out = [f"knowledge_trace concepts={p.get('concepts')} updates={p.get('total_updates')}"]
        for r in rows[: max(1, int(max_items))]:
            out.append(
                f"- {r.get('concept_id')}: p={float(r.get('p_mastery', 0.0)):.3f} "
                f"u={float(r.get('uncertainty', 0.0)):.3f} fr={float(r.get('forget_rate', 0.0)):.4f} "
                f"seen_step={int(r.get('last_seen_step', 0))}"
            )
        txt = "\n".join(out).strip()
        return txt[: max(200, int(max_chars))]
