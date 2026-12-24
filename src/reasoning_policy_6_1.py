# Source Generated with Decompyle++ and Antigravity Reconstruction
# File: reasoning_policy_6_1.py (Python 3.10)

from __future__ import annotations
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

def _safe_id(s: Optional[str] = None) -> str:
    if not s:
        return 'default'
    s = str(s).strip()
    if not s:
        return 'default'
    s = re.sub('[^a-zA-Z0-9._-]+', '_', s)
    return s[:64]


def _clamp(x: Any, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        val = float(x)
    except (ValueError, TypeError):
        val = 0.0
    return max(lo, min(hi, val))


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v) > 0
    if not v:
        return False
    s = str(v).strip().lower()
    return s in frozenset({'true', 'yes', 'on', '1', 'y'})


@dataclass
class PolicyDecision:
    ts: float
    mode: str = 'PolicyDecision'
    route: str = 'respond'
    force_action_name: str = ''
    preferred_action_names: List[str] = field(default_factory=list)
    confidence: float = 0.5
    uncertainty: float = 0.5
    rationale: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)


class ReasoningPolicy61:
    '''
    Single interface for turn-level reasoning control.
    - decide_chat(...) => final chat route
    - decide_tutor(...) => action intent over candidate actions
    - learn(...) => lightweight online adaptation
    '''
    
    def __init__(self, *, base_dir: str, profile_id: str):
        self.base_dir = base_dir
        self.profile_id = _safe_id(profile_id)
        self.weights = {
            'reasoning': 1.0,
            'memory': 1.0,
            'retrieval': 1.0,
            'tooling': 1.0,
            'clarify': 1.0,
            'respond': 1.0
        }
        self.domain_weights = {}
        self.domain_blend_global_max = _clamp(float(os.environ.get('ZEUS_REASONING_GLOBAL_WEIGHT_MAX', '0.85')))
        self.domain_blend_global_min = _clamp(float(os.environ.get('ZEUS_REASONING_GLOBAL_WEIGHT_MIN', '0.20')))
        if self.domain_blend_global_min > self.domain_blend_global_max:
            self.domain_blend_global_min = self.domain_blend_global_max
        self.domain_warmup = max(1.0, float(os.environ.get('ZEUS_REASONING_DOMAIN_WARMUP', '24')))
        self.max_domains = max(16, int(os.environ.get('ZEUS_REASONING_MAX_DOMAINS', '96')))
        self.transfer_guard_enabled = os.environ.get('ZEUS_REASONING_TRANSFER_GUARD', '1') == '1'
        self.transfer_guard_neg_threshold = float(os.environ.get('ZEUS_REASONING_TRANSFER_NEG_THRESH', '-0.015'))
        self.transfer_guard_pos_threshold = float(os.environ.get('ZEUS_REASONING_TRANSFER_POS_THRESH', '0.010'))
        self.transfer_guard_trigger = max(1, int(os.environ.get('ZEUS_REASONING_TRANSFER_TRIGGER', '2')))
        self.transfer_guard_recover = max(1, int(os.environ.get('ZEUS_REASONING_TRANSFER_RECOVER', '3')))
        self.transfer_guard_up = _clamp(float(os.environ.get('ZEUS_REASONING_TRANSFER_UP', '0.22')), 0.01, 1.0)
        self.transfer_guard_down = _clamp(float(os.environ.get('ZEUS_REASONING_TRANSFER_DOWN', '0.10')), 0.01, 1.0)
        self.transfer_guard_max_penalty = _clamp(float(os.environ.get('ZEUS_REASONING_TRANSFER_MAX_PENALTY', '0.90')), 0.0, 1.0)
        self.transfer_local_explore_bonus = _clamp(float(os.environ.get('ZEUS_REASONING_LOCAL_EXPLORE_BONUS', '0.20')), 0.0, 1.0)
        self.contradiction_window_sec = max(30.0, min(1800.0, float(os.environ.get('ZEUS_REASONING_CONTRADICTION_WINDOW_SEC', '240'))))
        self._contradiction_last_seen = {}
        self.no_lecture_when_gate = os.environ.get('ZEUS_REASONING_NO_LECTURE_WHEN_GATE', '1') == '1'
        self.replay_max = max(64, int(os.environ.get('ZEUS_REASONING_REPLAY_MAX', '4000')))
        self.replay_offline_steps = max(0, int(os.environ.get('ZEUS_REASONING_REPLAY_STEPS', '20')))
        self.replay_offline_lr = _clamp(float(os.environ.get('ZEUS_REASONING_REPLAY_LR', '0.04')), 0.001, 0.2)
        self.ineffective_quality_threshold = _clamp(float(os.environ.get('ZEUS_REASONING_INEFFECTIVE_Q', '0.56')))
        self.ineffective_delta_threshold = float(os.environ.get('ZEUS_REASONING_INEFFECTIVE_DELTA', '-0.01'))
        self.ineffective_penalty_up = _clamp(float(os.environ.get('ZEUS_REASONING_INEFFECTIVE_UP', '0.12')), 0.01, 0.6)
        self.ineffective_penalty_down = _clamp(float(os.environ.get('ZEUS_REASONING_INEFFECTIVE_DOWN', '0.05')), 0.01, 0.4)
        self.ineffective_penalty_max = _clamp(float(os.environ.get('ZEUS_REASONING_INEFFECTIVE_MAX', '0.60')), 0.1, 0.95)
        self.replay_buffer = []
        self.action_penalties = {}
        self.learn_state = {
            'updates': 0.0,
            'quality_ema': 0.5,
            'reward_ema': 0.0,
            'rubric_delta_ema': 0.0,
            'retention_delta_ema': 0.0
        }
        self.last = None
        self.history = []
        self._dirty_ops = 0
        self._last_save_ts = time.time()
        self._save_every_ops = int(os.environ.get('ZEUS_REASONING_POLICY_SAVE_EVERY_OPS', '6'))
        self._save_every_sec = float(os.environ.get('ZEUS_REASONING_POLICY_SAVE_EVERY_SEC', '8'))
        
        self._load()

    def _path(self) -> str:
        os.makedirs(self.base_dir, exist_ok=True)
        return os.path.join(self.base_dir, f"{self.profile_id}.reasoning_policy.json")

    def set_profile_id(self, profile_id: str) -> None:
        self.profile_id = _safe_id(profile_id)
        self.last = None
        self.history = []
        self.weights = {
            'reasoning': 1.0,
            'memory': 1.0,
            'retrieval': 1.0,
            'tooling': 1.0,
            'clarify': 1.0,
            'respond': 1.0
        }
        self.domain_weights = {}
        self.replay_buffer = []
        self.action_penalties = {}
        self.learn_state = {
            'updates': 0.0,
            'quality_ema': 0.5,
            'reward_ema': 0.0,
            'rubric_delta_ema': 0.0,
            'retention_delta_ema': 0.0
        }
        self._dirty_ops = 0
        self._last_save_ts = time.time()
        self._contradiction_last_seen = {}
        self._load()

    def _mark_dirty(self, force: bool = False) -> None:
        self._dirty_ops += 1
        now = time.time()
        if force or self._dirty_ops >= self._save_every_ops or (now - self._last_save_ts) >= self._save_every_sec:
            self._save()

    def flush(self) -> None:
        self._mark_dirty(force=True)

    def _save(self) -> None:
        payload = {
            'profile_id': self.profile_id,
            'updated_at': time.time(),
            'weights': dict(self.weights),
            'domain_weights': dict(self.domain_weights),
            'replay_buffer': list(self.replay_buffer[-self.replay_max:]),
            'action_penalties': dict(self.action_penalties),
            'learn_state': dict(self.learn_state),
            'last': asdict(self.last) if self.last is not None else None,
            'history': [asdict(h) for h in self.history[-120:]]
        }
        p = self._path()
        try:
            with open(p, 'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            self._dirty_ops = 0
            self._last_save_ts = time.time()
        except Exception:
            pass

    def _load(self) -> None:
        p = self._path()
        if not os.path.exists(p):
            return
        try:
            with open(p, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Load weights
            w = data.get('weights', {})
            for k in self.weights.keys():
                if k in w:
                    self.weights[k] = float(w[k])
                    
            # Load domain_weights
            dws = data.get('domain_weights', {})
            for dk, dv in dws.items():
                if isinstance(dv, dict):
                    row = {
                        'weights': {k: float(v) for k, v in dv.get('weights', {}).items() if k in self.weights},
                        'n': float(dv.get('n', 0.0)),
                        'last_ts': float(dv.get('last_ts', 0.0)),
                        'features': dict(dv.get('features', {})),
                        'guard': {
                            'level': float(dv.get('guard', {}).get('level', 0.0)),
                            'bad_streak': float(dv.get('guard', {}).get('bad_streak', 0.0)),
                            'good_streak': float(dv.get('guard', {}).get('good_streak', 0.0)),
                            'last_signal': float(dv.get('guard', {}).get('last_signal', 0.0))
                        },
                        'route_counts': {k: float(v) for k, v in dv.get('route_counts', {}).items() if k in self.weights}
                    }
                    self.domain_weights[str(dk).strip().lower()] = row
                    
            # Load replay_buffer
            arr = data.get('replay_buffer', [])
            if isinstance(arr, list):
                self.replay_buffer = list(arr[-self.replay_max:])
                
            # Load action_penalties
            ap_in = data.get('action_penalties', {})
            for ck, r2 in ap_in.items():
                if isinstance(r2, dict):
                    ap_out = {}
                    for act, stat in r2.items():
                        if isinstance(stat, dict):
                            ap_out[str(act).strip().upper()] = {
                                'penalty': float(stat.get('penalty', 0.0)),
                                'bad_streak': float(stat.get('bad_streak', 0.0)),
                                'good_streak': float(stat.get('good_streak', 0.0)),
                                'n': float(stat.get('n', 0.0))
                            }
                    self.action_penalties[str(ck).strip().lower()] = ap_out
                    
            # Load learn_state
            ls = data.get('learn_state', {})
            self.learn_state = {
                'updates': float(ls.get('updates', 0.0)),
                'quality_ema': float(ls.get('quality_ema', 0.5)),
                'reward_ema': float(ls.get('reward_ema', 0.0)),
                'rubric_delta_ema': float(ls.get('rubric_delta_ema', 0.0)),
                'retention_delta_ema': float(ls.get('retention_delta_ema', 0.0))
            }
            
            # Load last decision
            out = data.get('last')
            if isinstance(out, dict):
                self.last = PolicyDecision(
                    ts=float(out.get('ts', time.time())),
                    mode=str(out.get('mode', 'chat')),
                    route=str(out.get('route', 'respond')),
                    force_action_name=str(out.get('force_action_name', '')),
                    preferred_action_names=list(out.get('preferred_action_names', [])),
                    confidence=float(out.get('confidence', 0.5)),
                    uncertainty=float(out.get('uncertainty', 0.5)),
                    rationale=list(out.get('rationale', [])),
                    evidence=dict(out.get('evidence', {}))
                )
                
            # Load history
            hist = data.get('history', [])
            self.history = []
            for r in hist:
                if isinstance(r, dict):
                    self.history.append(PolicyDecision(
                        ts=float(r.get('ts', time.time())),
                        mode=str(r.get('mode', 'chat')),
                        route=str(r.get('route', 'respond')),
                        force_action_name=str(r.get('force_action_name', '')),
                        preferred_action_names=list(r.get('preferred_action_names', [])),
                        confidence=float(r.get('confidence', 0.5)),
                        uncertainty=float(r.get('uncertainty', 0.5)),
                        rationale=list(r.get('rationale', [])),
                        evidence=dict(r.get('evidence', {}))
                    ))
            self.history = self.history[-120:]
            self._last_save_ts = time.time()
            
        except Exception:
            pass

    def _record(self, d: PolicyDecision) -> PolicyDecision:
        self.last = d
        self.history.append(d)
        self.history = self.history[-120:]
        self._mark_dirty()
        return d

    def _domain_key(self, domain_id: str, domain_features: Optional[Dict[str, Any]]) -> str:
        if not domain_id:
            raw = ''
        else:
            raw = str(domain_id).strip().lower()
        if raw and isinstance(domain_features, dict):
            if not domain_features.get('domain') and domain_features.get('subject') and domain_features.get('source_group'):
                raw = str(domain_features.get('source_group', '')).strip().lower()
        if not raw:
            return 'general'
        return raw

    def _domain_bucket(self, domain_key: str, create: bool = False) -> Optional[Dict[str, Any]]:
        if not domain_key:
            k = 'general'
        else:
            k = str(domain_key).strip().lower()
            if not k:
                k = 'general'
                
        row = self.domain_weights.get(k)
        if row is not None:
            return row
        if not create:
            return None
            
        row = {
            'weights': {name: float(v) for name, v in self.weights.items()},
            'n': 0.0,
            'last_ts': time.time(),
            'guard': {
                'level': 0.0,
                'bad_streak': 0.0,
                'good_streak': 0.0,
                'last_signal': 0.0
            },
            'route_counts': {name: 0.0 for name in self.weights.keys()},
            'features': {}
        }
        self.domain_weights[k] = row
        return row

    def _global_weight(self, domain_n: float) -> float:
        n = max(0.0, float(domain_n))
        alpha = min(1.0, n / max(1.0, float(self.domain_warmup)))
        return float(self.domain_blend_global_max - (self.domain_blend_global_max - self.domain_blend_global_min) * alpha)

    def _guard_level(self, row: Optional[Dict[str, Any]]) -> float:
        if not row:
            return 0.0
        g = row.get('guard')
        if not g:
            return 0.0
        return _clamp(float(g.get('level', 0.0)))

    def _effective_global_weight(self, domain_n: float, guard_level: float) -> float:
        base = float(self._global_weight(domain_n))
        if not self.transfer_guard_enabled:
            return base
        penalty = 1.0 - float(self.transfer_guard_max_penalty) * _clamp(float(guard_level))
        return _clamp(base * penalty, 0.02, base)

    def _blend_weights(self, domain_id: str, domain_features: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        dkey = self._domain_key(domain_id, domain_features)
        drow = self._domain_bucket(dkey, False)
        
        if drow:
            dweights = dict(drow.get('weights', {}))
            route_counts = dict(drow.get('route_counts', {}))
            dn = float(drow.get('n', 0.0))
        else:
            dweights = {}
            route_counts = {}
            dn = 0.0
            
        guard_level = float(self._guard_level(drow))
        gw = self._effective_global_weight(dn, guard_level)
        
        out = {}
        for k in self.weights.keys():
            g = float(self.weights.get(k, 1.0))
            d = float(dweights.get(k, g))
            out[k] = float(gw * g + (1.0 - gw) * d)
            
        return {
            'domain_id': dkey,
            'domain_n': dn,
            'global_weight': gw,
            'guard_level': guard_level,
            'route_counts': {k: float(route_counts.get(k, 0.0)) for k in self.weights.keys()},
            'weights': out
        }

    def _prune_domains(self) -> None:
        if len(self.domain_weights) <= int(self.max_domains):
            return
        ranked = []
        for k, row in list(self.domain_weights.items()):
            n = float(row.get('n', 0.0)) if row else 0.0
            ts = float(row.get('last_ts', 0.0)) if row else 0.0
            ranked.append((k, n, ts))
        ranked.sort(key=lambda x: (x[1], x[2]))
        drop_n = max(0, len(ranked) - int(self.max_domains))
        for k, _, _ in ranked[:drop_n]:
            self.domain_weights.pop(k, None)

    def _top_domains(self, limit: int) -> List[Dict[str, Any]]:
        rows = []
        for k, row in list(self.domain_weights.items()):
            weights = dict(row.get('weights', {})) if row else {}
            top_name = ''
            top_score = 0.0
            if weights:
                top_name, top_score = max(weights.items(), key=lambda kv: float(kv[1]))
            n = float(row.get('n', 0.0)) if row else 0.0
            ts = float(row.get('last_ts', 0.0)) if row else 0.0
            rows.append({
                'domain': str(k),
                'n': n,
                'last_ts': ts,
                'top_route': str(top_name),
                'top_route_weight': float(top_score),
                'guard_level': float(self._guard_level(row)),
                'global_weight': float(self._effective_global_weight(n, self._guard_level(row)))
            })
        rows.sort(key=lambda r: (float(r.get('n', 0.0)), float(r.get('last_ts', 0.0))), reverse=True)
        return rows[:max(1, int(limit))]

    def domain_transfer_rows(self, limit: int) -> List[Dict[str, Any]]:
        rows = []
        for r in self._top_domains(max(1, int(limit))):
            domain = str(r.get('domain', ''))
            dn = float(r.get('n', 0.0))
            drow = self._domain_bucket(domain, False)
            guard_level = float(self._guard_level(drow))
            gw = float(self._effective_global_weight(dn, guard_level))
            feats = dict(drow.get('features', {})) if drow else {}
            
            rows.append({
                'domain': domain,
                'n': dn,
                'global_weight': gw,
                'domain_weight': float(max(0.0, 1.0 - gw)),
                'guard_level': guard_level,
                'top_route': str(r.get('top_route', '')),
                'top_route_weight': float(r.get('top_route_weight', 0.0)),
                'source_group': str(feats.get('source_group', '')),
                'tags': list(feats.get('tags', [])),
                'last_ts': float(r.get('last_ts', 0.0))
            })
        return rows

    def render_transfer_table(self, max_rows: int = 16, max_chars: int = 4000) -> str:
        rows = self.domain_transfer_rows(max_rows)
        if not rows:
            return 'REASONING_POLICY_TRANSFER:\n(no domain rows yet)'
        lines = ['REASONING_POLICY_TRANSFER:']
        lines.append('domain | n | g_w | d_w | guard | top_route | top_w | source_group')
        lines.append('----------------------------------------------------------------------------------------------------')
        for r in rows:
            domain = str(r.get('domain', '-'))
            n = float(r.get('n', 0.0))
            gw = float(r.get('global_weight', 0.0))
            dw = float(r.get('domain_weight', 0.0))
            gl = float(r.get('guard_level', 0.0))
            top_route = str(r.get('top_route', '-'))
            top_w = float(r.get('top_route_weight', 0.0))
            source_group = str(r.get('source_group', '-'))
            lines.append(f"{domain[:26]:<26} | {n:>4.0f} | {gw:>4.2f} | {dw:>4.2f} | {gl:>5.2f} | {top_route[:12]:<12} | {top_w:>5.2f} | {source_group[:14]}")
        out = '\n'.join(lines)
        return out[:max(120, int(max_chars))]

    def _gate_thresholds(self) -> Dict[str, float]:
        return {
            'confidence_min': _clamp(float(os.environ.get('ZEUS_REASONING_GATE_CONFIDENCE_MIN', '0.58'))),
            'uncertainty_test': _clamp(float(os.environ.get('ZEUS_REASONING_GATE_UNCERTAINTY_TEST', '0.72'))),
            'contradictions_min': float(max(1, int(os.environ.get('ZEUS_REASONING_GATE_CONTRADICTIONS_MIN', '2')))),
            'proof_confidence_min': _clamp(float(os.environ.get('ZEUS_REASONING_PROOF_CONF_MIN', '0.62'))),
            'contradiction_severity_gate': _clamp(float(os.environ.get('ZEUS_REASONING_CONTRADICTION_SEVERITY_GATE', '0.70')))
        }

    def _dedupe_contradiction_count(self, keys: List[str], now_ts: float) -> int:
        if not keys:
            return 0
        unique_keys = []
        seen = set()
        for key in keys:
            txt = str(key).strip().lower()
            if not txt:
                continue
            if txt in seen:
                continue
            seen.add(txt)
            unique_keys.append(txt[:160])
        if not unique_keys:
            return 0
        n = 0
        for key in unique_keys:
            last = float(self._contradiction_last_seen.get(key, 0.0))
            if now_ts - last >= float(self.contradiction_window_sec):
                n += 1
                self._contradiction_last_seen[key] = float(now_ts)
        cutoff = float(now_ts) - max(120.0, 2.0 * float(self.contradiction_window_sec))
        self._contradiction_last_seen = {k: float(v) for k, v in self._contradiction_last_seen.items() if float(v) >= cutoff}
        return int(max(0, n))

    def _extract_gate_signals(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        reasoning_conf = _clamp(obs.get('reasoning_confidence', 0.0))
        belief_conf = _clamp(obs.get('belief_confidence', 0.0))
        
        proof_conf_raw = obs.get('proof_confidence')
        if proof_conf_raw is None:
            proof_conf_raw = obs.get('native_reasoning_proof_confidence')
        if proof_conf_raw is None:
            proof_conf_raw = obs.get('reasoning_proof_confidence')
        proof_conf = _clamp(proof_conf_raw if proof_conf_raw is not None else 0.0)
        
        direct_conf = obs.get('confidence')
        if direct_conf is None:
            if 'belief_confidence' in obs or 'reasoning_confidence' in obs:
                confidence = max(belief_conf, reasoning_conf)
            else:
                confidence = 0.75
        else:
            confidence = _clamp(float(direct_conf))
            
        selected_action_sd = _clamp(obs.get('selected_action_sd', obs.get('action_sd', obs.get('action_uncertainty', 0.0))))
        selected_bloom_sd = _clamp(obs.get('selected_bloom_sd', obs.get('bloom_sd', obs.get('bloom_uncertainty', 0.0))))
        uncertainty_obs = _clamp(obs.get('uncertainty', 0.5))
        uncertainty = _clamp(max(uncertainty_obs, selected_action_sd, selected_bloom_sd))
        
        contradictions_total_raw = int(obs.get('belief_contradictions_total', obs.get('contradictions_total', obs.get('contradictions', 0))))
        keys_in = obs.get('contradiction_keys', [])
        keys = [str(x).strip().lower() for x in keys_in if str(x).strip()]
        
        now_ts = float(time.time())
        if keys:
            contradictions_total = int(self._dedupe_contradiction_count(keys, now_ts))
        else:
            contradictions_total = int(max(0, contradictions_total_raw))
            
        sev_in = obs.get('contradiction_severity')
        if sev_in is None:
            sev_in = obs.get('contradictions_max_severity')
        if sev_in is None:
            sev_in = obs.get('contradictions_avg_severity')
        if sev_in is None:
            contradiction_severity = _clamp(float(max(0, contradictions_total)) * 0.35)
        else:
            contradiction_severity = _clamp(float(sev_in))
            
        solver_timeout = bool(obs.get('solver_timeout', False))
        solver_unknown = bool(obs.get('solver_unknown', False))
        solver_unsat = bool(obs.get('solver_unsat', False))
        query_type = str(obs.get('query_type', '')).strip().lower()
        
        required_evidence = _to_bool(obs.get('requires_evidence', obs.get('required_evidence', False)))
        used_evidence = _to_bool(obs.get('grounded', obs.get('used_evidence', False)))
        
        had_evidence_raw = obs.get('had_evidence_available', obs.get('had_evidence', obs.get('rag_hit_count', obs.get('rag_hits', 0))))
        had_evidence = _to_bool(had_evidence_raw) or (isinstance(had_evidence_raw, int) and had_evidence_raw > 0)
        
        missing_evidence = bool(_to_bool(obs.get('missing_evidence', not used_evidence)) and required_evidence and had_evidence)
        
        has_contradiction = bool(obs.get('belief_has_contradiction', obs.get('has_contradiction', contradictions_total > 0 or contradiction_severity > 0)))
        
        return {
            'reasoning_confidence': reasoning_conf,
            'belief_confidence': belief_conf,
            'proof_confidence': proof_conf,
            'confidence': confidence,
            'selected_action_sd': selected_action_sd,
            'selected_bloom_sd': selected_bloom_sd,
            'uncertainty_obs': uncertainty_obs,
            'uncertainty': uncertainty,
            'contradictions_total_raw': contradictions_total_raw,
            'contradictions_total': contradictions_total,
            'contradiction_severity': contradiction_severity,
            'solver_timeout': solver_timeout,
            'solver_unknown': solver_unknown,
            'solver_unsat': solver_unsat,
            'query_type': query_type,
            'required_evidence': required_evidence,
            'used_evidence': used_evidence,
            'had_evidence': had_evidence,
            'missing_evidence': missing_evidence,
            'has_contradiction': has_contradiction
        }

    def _deep_mode_thresholds(self) -> Dict[str, float]:
        return {
            'uncertainty': _clamp(float(os.environ.get('ZEUS_REASONING_DEEP_UNCERTAINTY_GATE', '0.76'))),
            'action_sd': _clamp(float(os.environ.get('ZEUS_REASONING_DEEP_ACTION_SD_GATE', '0.22'))),
            'bloom_sd': _clamp(float(os.environ.get('ZEUS_REASONING_DEEP_BLOOM_SD_GATE', '0.22'))),
            'contradiction_score': _clamp(float(os.environ.get('ZEUS_REASONING_DEEP_CONTRADICTION_SCORE_GATE', '0.45')))
        }

    def _deep_reasoning_directive(self, sig: Dict[str, Any]) -> Dict[str, Any]:
        thr = self._deep_mode_thresholds()
        unc = float(sig.get('uncertainty', 0.5))
        a_sd = float(sig.get('selected_action_sd', 0.0))
        b_sd = float(sig.get('selected_bloom_sd', 0.0))
        contradictions_total = int(sig.get('contradictions_total', 0))
        contradiction_severity = float(sig.get('contradiction_severity', 0.0))
        
        contradiction_score = _clamp(0.6 * contradiction_severity + 0.4 * min(1.0, float(max(0, contradictions_total)) / 3.0))
        missing_evidence = bool(sig.get('missing_evidence', False))
        
        reasons = []
        if unc >= float(thr['uncertainty']):
            reasons.append(f"uncertainty:{unc:.2f}")
        if a_sd >= float(thr['action_sd']):
            reasons.append(f"action_sd:{a_sd:.2f}")
        if b_sd >= float(thr['bloom_sd']):
            reasons.append(f"bloom_sd:{b_sd:.2f}")
        if missing_evidence:
            reasons.append('missing_evidence')
        if bool(sig.get('has_contradiction')) or contradiction_score >= float(thr['contradiction_score']):
            reasons.append(f"contradiction_score:{contradiction_score:.2f}")
            
        force = bool(reasons)
        return {
            'force': force,
            'reasons': reasons[:8],
            'thresholds': thr,
            'contradiction_score': contradiction_score,
            'missing_evidence': missing_evidence,
            'preferred_actions': [
                'SOCRATIC_QUESTION',
                'ASK_STUDENT_TO_TEACH_BACK',
                'ASK_CHECKPOINT_QUIZ',
                'REVIEW_PREREQ',
                'GIVE_HINT'
            ]
        }

    def _pick_first_action(self, available: List[str], preferred: List[str]) -> Optional[str]:
        avail = [str(a).strip().upper() for a in available if str(a).strip()]
        pref = [str(a).strip().upper() for a in preferred if str(a).strip()]
        if not avail:
            if pref:
                return pref[0]
            return 'SOCRATIC_QUESTION'
        aset = set(avail)
        for p in pref:
            if p in aset:
                return p
        return avail[0]

    def _is_lecture_action(self, action_name: str) -> bool:
        if not action_name:
            return False
        a = str(action_name).strip().upper()
        return a in frozenset({'EXPLAIN_SIMPLE', 'SUMMARIZE_KEYPOINTS', 'EXPLAIN_ANALOGY'})

    def _pick_nonlecture_action(self, available: List[str], preferred: List[str], fallback: str = 'SOCRATIC_QUESTION') -> str:
        avail = [str(a).strip().upper() for a in available if str(a).strip()]
        pref = [str(a).strip().upper() for a in preferred if str(a).strip()]
        if not avail:
            return str(fallback).strip().upper()
            
        non_lecture = [a for a in avail if not self._is_lecture_action(a)]
        cand = non_lecture if (self.no_lecture_when_gate and non_lecture) else avail
        aset = set(cand)
        for p in pref:
            if p in aset:
                return p
        return cand[0]

    def _concept_key(self, domain_id: str, concept_id: str, domain_features: Optional[Dict[str, Any]]) -> str:
        parts = []
        d = str(domain_id).strip().lower() if domain_id else ''
        c = str(concept_id).strip().lower() if concept_id else ''
        
        if d and isinstance(domain_features, dict):
            if not domain_features.get('domain') and domain_features.get('subject'):
                d = str(domain_features.get('subject', '')).strip().lower()
        if d:
            parts.append(d)
        if c:
            parts.append(c)
        if not parts:
            return 'global'
        return '|'.join(parts)

    def _action_penalty(self, concept_key: str, action_name: str) -> float:
        ck = str(concept_key).strip().lower() if concept_key else 'global'
        a = str(action_name).strip().upper()
        if not a:
            return 0.0
        row = self.action_penalties.get(ck, {})
        if a not in row:
            return 0.0
        return float(_clamp(float(row.get(a, {}).get('penalty', 0.0)), 0.0, self.ineffective_penalty_max))

    def _update_action_penalty(self, concept_key: str, action_name: str, quality: float, rubric_delta: Optional[float], retention_delta: Optional[float]) -> None:
        ck = str(concept_key).strip().lower() if concept_key else 'global'
        act = str(action_name).strip().upper()
        if not act:
            return
        if ck not in self.action_penalties:
            self.action_penalties[ck] = {}
        c_row = self.action_penalties[ck]
        
        stat = c_row.get(act, {
            'penalty': 0.0,
            'bad_streak': 0.0,
            'good_streak': 0.0,
            'n': 0.0
        })
        
        q = float(_clamp(float(quality)))
        rd = 0.0 if rubric_delta is None else float(rubric_delta)
        td = 0.0 if retention_delta is None else float(retention_delta)
        delta_signal = float(0.55 * rd + 0.45 * td)
        
        bad = bool(q < float(self.ineffective_quality_threshold) or delta_signal <= float(self.ineffective_delta_threshold))
        if bad:
            stat['bad_streak'] = float(stat.get('bad_streak', 0.0)) + 1.0
            stat['good_streak'] = 0.0
            stat['penalty'] = float(_clamp(float(stat.get('penalty', 0.0)) + float(self.ineffective_penalty_up), 0.0, self.ineffective_penalty_max))
        else:
            stat['good_streak'] = float(stat.get('good_streak', 0.0)) + 1.0
            stat['bad_streak'] = max(0.0, float(stat.get('bad_streak', 0.0)) - 0.5)
            stat['penalty'] = float(_clamp(float(stat.get('penalty', 0.0)) - float(self.ineffective_penalty_down), 0.0, self.ineffective_penalty_max))
            
        stat['n'] = float(stat.get('n', 0.0)) + 1.0
        c_row[act] = stat
        
        # Sort and keep top 24 active action penalties
        items = sorted(c_row.items(), key=lambda kv: float(kv[1].get('penalty', 0.0)), reverse=True)[:24]
        self.action_penalties[ck] = dict(items)
        
        # Keep action penalties dictionary pruned to 256 keys
        if len(self.action_penalties) > 256:
            for k in list(self.action_penalties.keys())[:-256]:
                self.action_penalties.pop(k, None)

    def _tutor_hard_gate(self, obs: Dict[str, Any], available_actions: List[str]) -> Dict[str, Any]:
        thr = self._gate_thresholds()
        sig = self._extract_gate_signals(obs)
        deep = self._deep_reasoning_directive(sig)
        
        conf_min = float(thr['confidence_min'])
        unc_test = float(thr['uncertainty_test'])
        ctr_min = int(thr['contradictions_min'])
        ctr_sev = float(thr['contradiction_severity_gate'])
        proof_conf_min = float(thr['proof_confidence_min'])
        
        rem_turns = int(obs.get('contradiction_remediation_turns', 0))
        
        if float(sig['contradiction_severity']) >= ctr_sev:
            if rem_turns >= 2:
                action = self._pick_nonlecture_action(available_actions, [
                    'ASK_CHECKPOINT_QUIZ',
                    'SOCRATIC_QUESTION',
                    'ASK_STUDENT_TO_TEACH_BACK'
                ])
                return {
                    'triggered': True,
                    'gate': 'contradiction_retest_after_remediation',
                    'force_action_name': action,
                    'rationale': [
                        'hard_gate:contradiction->retest_after_remediation',
                        f"remediation_turns={int(rem_turns)}",
                        f"sev={float(sig['contradiction_severity']):.2f}"
                    ],
                    'signals': sig,
                    'thresholds': thr
                }
            action = self._pick_nonlecture_action(available_actions, [
                'REVIEW_PREREQ',
                'GIVE_HINT',
                'SOCRATIC_QUESTION',
                'ASK_CHECKPOINT_QUIZ'
            ])
            return {
                'triggered': True,
                'gate': 'contradiction_severity_remediate',
                'force_action_name': action,
                'rationale': [
                    'hard_gate:contradiction_severity->remediate',
                    f"sev={float(sig['contradiction_severity']):.2f}",
                    f"threshold={ctr_sev:.2f}"
                ],
                'signals': sig,
                'thresholds': thr
            }
            
        if bool(sig['has_contradiction']) or int(sig['contradictions_total']) >= ctr_min:
            if rem_turns >= 2:
                action = self._pick_nonlecture_action(available_actions, [
                    'ASK_CHECKPOINT_QUIZ',
                    'SOCRATIC_QUESTION',
                    'ASK_STUDENT_TO_TEACH_BACK'
                ])
                return {
                    'triggered': True,
                    'gate': 'contradiction_retest_after_remediation',
                    'force_action_name': action,
                    'rationale': [
                        'hard_gate:contradiction->retest_after_remediation',
                        f"remediation_turns={int(rem_turns)}",
                        f"contradictions={int(sig['contradictions_total'])}"
                    ],
                    'signals': sig,
                    'thresholds': thr
                }
            action = self._pick_nonlecture_action(available_actions, [
                'REVIEW_PREREQ',
                'GIVE_HINT',
                'SOCRATIC_QUESTION',
                'ASK_CHECKPOINT_QUIZ'
            ])
            return {
                'triggered': True,
                'gate': 'contradiction_remediate',
                'force_action_name': action,
                'rationale': [
                    'hard_gate:contradiction->remediate',
                    f"contradictions={int(sig['contradictions_total'])}",
                    f"threshold={ctr_min}"
                ],
                'signals': sig,
                'thresholds': thr
            }
            
        if bool(deep.get('force')):
            action = self._pick_nonlecture_action(available_actions, deep.get('preferred_actions', []), 'SOCRATIC_QUESTION')
            return {
                'triggered': True,
                'gate': 'deep_reasoning_mode',
                'force_action_name': action,
                'rationale': ['hard_gate:deep_reasoning_mode'] + list(deep.get('reasons', []))[:5],
                'signals': sig,
                'thresholds': thr,
                'deep': deep
            }
            
        if float(sig['uncertainty']) > unc_test:
            action = self._pick_nonlecture_action(available_actions, [
                'ASK_CHECKPOINT_QUIZ',
                'SOCRATIC_QUESTION',
                'ASK_STUDENT_TO_TEACH_BACK'
            ])
            return {
                'triggered': True,
                'gate': 'high_uncertainty_test',
                'force_action_name': action,
                'rationale': [
                    'hard_gate:uncertainty->test',
                    f"unc={float(sig['uncertainty']):.2f}",
                    f"threshold={unc_test:.2f}"
                ],
                'signals': sig,
                'thresholds': thr
            }
            
        if float(sig['proof_confidence']) > 0.0 and float(sig['proof_confidence']) < proof_conf_min:
            action = self._pick_nonlecture_action(available_actions, [
                'SOCRATIC_QUESTION',
                'ASK_STUDENT_TO_TEACH_BACK',
                'REVIEW_PREREQ'
            ])
            return {
                'triggered': True,
                'gate': 'low_proof_confidence_ask',
                'force_action_name': action,
                'rationale': [
                    'hard_gate:proof_confidence->ask',
                    f"proof_conf={float(sig['proof_confidence']):.2f}",
                    f"threshold={proof_conf_min:.2f}"
                ],
                'signals': sig,
                'thresholds': thr
            }
            
        if float(sig['confidence']) < conf_min:
            action = self._pick_nonlecture_action(available_actions, [
                'SOCRATIC_QUESTION',
                'ASK_STUDENT_TO_TEACH_BACK',
                'REVIEW_PREREQ'
            ])
            return {
                'triggered': True,
                'gate': 'low_confidence_ask',
                'force_action_name': action,
                'rationale': [
                    'hard_gate:confidence->ask',
                    f"conf={float(sig['confidence']):.2f}",
                    f"threshold={conf_min:.2f}"
                ],
                'signals': sig,
                'thresholds': thr
            }
            
        return {
            'triggered': False,
            'signals': sig,
            'thresholds': thr
        }

    def decide_chat(self, obs: Dict[str, Any]) -> PolicyDecision:
        q = str(obs.get('user_text', ''))
        low = q.lower()
        
        # Check greetings or simple intents
        simple_greetings = ('hello', 'hi', 'hey', 'who are you', 'what is your name', 'your name', 'my name is')
        is_greeting = any(k in low for k in simple_greetings)
        
        simple_chat_intent = low.strip() in {'hello', 'hi', 'hey'}
        
        sig = self._extract_gate_signals(obs)
        thr = self._gate_thresholds()
        
        domain_id = str(obs.get('domain_id', ''))
        domain_features = obs.get('domain_features') if isinstance(obs.get('domain_features'), dict) else None
        blend = self._blend_weights(domain_id, domain_features)
        
        w = dict(self.weights)
        reasoning_conf = float(sig['reasoning_confidence'])
        belief_conf = float(sig['belief_confidence'])
        rag_score = float(obs.get('rag_score', 0.0))
        uncertainty = float(sig['uncertainty'])
        tool_error = float(obs.get('tool_error_rate', 0.0))
        hybrid_route = str(obs.get('hybrid_route', '')).strip().lower()
        
        deep = self._deep_reasoning_directive(sig)
        
        # 1. Contradictions Gate
        if bool(sig['has_contradiction']) or int(sig['contradictions_total']) >= int(thr['contradictions_min']):
            d = PolicyDecision(
                ts=time.time(),
                mode='chat',
                route='memory',
                force_action_name='',
                preferred_action_names=[],
                confidence=0.95,
                uncertainty=float(uncertainty),
                rationale=[
                    'hard_gate:contradiction->remediate',
                    f"contradictions={int(sig['contradictions_total'])}",
                    f"threshold={int(thr['contradictions_min'])}"
                ],
                evidence={
                    'hard_gate': 'contradiction_remediate',
                    'signals': sig,
                    'thresholds': thr,
                    'domain_id': domain_id,
                    'domain_n': blend.get('domain_n', 0.0),
                    'global_weight': blend.get('global_weight', 0.0)
                }
            )
            return self._record(d)
            
        # 2. High Uncertainty Gate - RELAXED to prevent deadlocks
        # Trip clarify gate only for extremely short or irrelevant messages
        if float(sig['uncertainty']) > float(thr['uncertainty_test']) and len(q.strip().split()) < 4 and rag_score < 0.15:
            d = PolicyDecision(
                ts=time.time(),
                mode='chat',
                route='clarify',
                force_action_name='',
                preferred_action_names=[],
                confidence=0.95,
                uncertainty=float(uncertainty),
                rationale=[
                    'hard_gate:uncertainty->test',
                    f"unc={float(sig['uncertainty']):.2f}",
                    f"threshold={float(thr['uncertainty_test']):.2f}"
                ],
                evidence={
                    'hard_gate': 'high_uncertainty_test',
                    'signals': sig,
                    'thresholds': thr,
                    'domain_id': domain_id,
                    'domain_n': blend.get('domain_n', 0.0),
                    'global_weight': blend.get('global_weight', 0.0)
                }
            )
            return self._record(d)
            
        # 3. Low Confidence Ask Gate - RELAXED
        if float(sig['confidence']) < float(thr['confidence_min']) and (simple_chat_intent or len(q.strip().split()) < 4):
            d = PolicyDecision(
                ts=time.time(),
                mode='chat',
                route='clarify',
                force_action_name='',
                preferred_action_names=[],
                confidence=0.95,
                uncertainty=float(uncertainty),
                rationale=[
                    'hard_gate:confidence->ask',
                    f"conf={float(sig['confidence']):.2f}",
                    f"threshold={float(thr['confidence_min']):.2f}"
                ],
                evidence={
                    'hard_gate': 'low_confidence_ask',
                    'signals': sig,
                    'thresholds': thr,
                    'domain_id': domain_id,
                    'domain_n': blend.get('domain_n', 0.0),
                    'global_weight': blend.get('global_weight', 0.0)
                }
            )
            return self._record(d)
            
        # 4. Deep Reasoning Mode Gate
        if bool(deep.get('force')):
            route = 'retrieval' if bool(deep.get('missing_evidence')) else 'reasoning'
            d = PolicyDecision(
                ts=time.time(),
                mode='chat',
                route=route,
                force_action_name='',
                preferred_action_names=[],
                confidence=0.92,
                uncertainty=float(uncertainty),
                rationale=['deep_mode_forced'] + list(deep.get('reasons', []))[:6],
                evidence={
                    'deep_mode': dict(deep),
                    'signals': sig,
                    'thresholds': thr,
                    'domain_id': domain_id,
                    'domain_n': blend.get('domain_n', 0.0),
                    'global_weight': blend.get('global_weight', 0.0)
                }
            )
            return self._record(d)
            
        # 5. Fallback scores matching
        reasoning_keywords = ('why', 'how', 'derive', 'prove')
        memory_keywords = ('who am i', 'my name', 'remember')
        retrieval_keywords = ('source', 'paper', 'book', 'pdf')
        
        reasoning_bonus = 0.15 if any(k in low for k in reasoning_keywords) else 0.0
        memory_bonus = 0.15 if any(k in low for k in memory_keywords) else 0.0
        retrieval_bonus = 0.15 if any(k in low for k in retrieval_keywords) else 0.0
        
        scores = {
            'reasoning': w['reasoning'] * (0.6 + reasoning_bonus),
            'memory': w['memory'] * (0.2 + memory_bonus),
            'retrieval': w['retrieval'] * (0.3 + retrieval_bonus),
            'tooling': w['tooling'] * (0.3 + (0.2 if low.startswith('/') else 0.0)),
            'clarify': w['clarify'] * 0.8 if uncertainty >= 0.78 else 0.0,
            'respond': w['respond'] * 0.35
        }
        
        # Blended weights & explore bonus
        guard_level = float(blend.get('guard_level', 0.0))
        if guard_level > 0:
            rc = dict(blend.get('route_counts', {}))
            for rk in list(scores.keys()):
                n_local = float(rc.get(rk, 0.0))
                scores[rk] = float(scores[rk] + float(self.transfer_local_explore_bonus) * guard_level / (1.0 + n_local) ** 0.5)
                
        if hybrid_route in scores:
            scores[hybrid_route] += 0.08
        if tool_error > 0:
            scores['clarify'] += 0.25
            
        route = max(scores.items(), key=lambda kv: float(kv[1]))[0]
        
        rationale = [
            f"route={route}",
            f"unc={uncertainty:.2f}",
            f"r={reasoning_conf:.2f}",
            f"b={belief_conf:.2f}",
            f"rag={rag_score:.2f}",
            f"domain={domain_id or 'general'}",
            f"gw={blend.get('global_weight', 0.0):.2f}"
        ]
        
        d = PolicyDecision(
            ts=time.time(),
            mode='chat',
            route=route,
            force_action_name='',
            preferred_action_names=[],
            confidence=float(_clamp(scores.get(route, 0.5))),
            uncertainty=float(uncertainty),
            rationale=rationale[:8],
            evidence={
                'scores': scores,
                'hybrid_route': hybrid_route,
                'domain_id': domain_id,
                'domain_n': blend.get('domain_n', 0.0),
                'global_weight': blend.get('global_weight', 0.0),
                'guard_level': guard_level,
                'blended_weights': dict(w)
            }
        )
        return self._record(d)

    def decide_tutor(self, obs: Dict[str, Any]) -> PolicyDecision:
        sig = self._extract_gate_signals(obs)
        deep = self._deep_reasoning_directive(sig)
        uncertainty = _clamp(float(sig.get('uncertainty', 0.5)))
        
        policy = str(obs.get('autonomy_policy', '')).strip().lower()
        action = str(obs.get('autonomy_action', '')).strip().upper()
        
        force_explain = bool(obs.get('force_explain', False))
        pending_assessment = bool(obs.get('pending_assessment', False))
        
        available = [str(a).strip().upper() for a in obs.get('candidate_action_names', [])]
        
        # Check tutor hard gate
        gate = self._tutor_hard_gate(obs, available)
        if gate.get('triggered'):
            selected = str(gate.get('force_action_name', '')).strip().upper()
            if selected not in available:
                selected = self._pick_nonlecture_action(available, [selected]) if selected else (available[0] if available else 'EXPLAIN_SIMPLE')
            if self.no_lecture_when_gate and self._is_lecture_action(selected):
                selected = self._pick_nonlecture_action(available, ['ASK_CHECKPOINT_QUIZ', 'SOCRATIC_QUESTION', 'REVIEW_PREREQ'])
                
            d = PolicyDecision(
                ts=time.time(),
                mode='tutor',
                route='tutor_control_hard_gate',
                force_action_name=selected,
                preferred_action_names=[selected],
                confidence=0.95,
                uncertainty=_clamp(uncertainty),
                rationale=list(gate.get('rationale', []))[:8],
                evidence={
                    'hard_gate': str(gate.get('gate', '')),
                    'signals': dict(gate.get('signals', {})),
                    'thresholds': dict(gate.get('thresholds', {})),
                    'deep_mode': dict(gate.get('deep', {})),
                    'available': available
                }
            )
            return self._record(d)
            
        # Map from policy category to actions
        pref_map = {
            'reasoning': ['SOCRATIC_QUESTION', 'GIVE_HINT', 'EXPLAIN_ANALOGY', 'EXPLAIN_SIMPLE'],
            'memory': ['SPACED_RECALL', 'REVIEW_PREREQ', 'ASK_STUDENT_TO_TEACH_BACK', 'SUMMARIZE_KEYPOINTS'],
            'retrieval': ['GIVE_EXAMPLE', 'REVIEW_PREREQ', 'SUMMARIZE_KEYPOINTS', 'EXPLAIN_ANALOGY'],
            'tooling': ['ASK_CHECKPOINT_QUIZ', 'GIVE_HINT', 'SOCRATIC_QUESTION']
        }
        
        preferred = list(pref_map.get(policy, []))
        forced = ''
        if action:
            forced = action
        elif policy == 'clarify' or uncertainty >= 0.8:
            forced = 'SOCRATIC_QUESTION'
            preferred = ['SOCRATIC_QUESTION', 'ASK_STUDENT_TO_TEACH_BACK']
            
        if force_explain:
            if uncertainty <= 0.35:
                forced = 'EXPLAIN_SIMPLE'
            preferred = ['EXPLAIN_SIMPLE'] + [p for p in preferred if p != 'EXPLAIN_SIMPLE']
            
        if pending_assessment:
            preferred = ['ASK_CHECKPOINT_QUIZ'] + [p for p in preferred if p != 'ASK_CHECKPOINT_QUIZ']
            
        if deep.get('force'):
            preferred = [p for p in deep.get('preferred_actions', [])] + preferred
            
        # Deduplicate preferred list while keeping candidates only
        avail_set = set(available)
        preferred = [p for p in preferred if p in avail_set]
        
        # Rationale
        rationale = [
            f"policy={policy or 'none'}",
            f"action={action or 'none'}",
            f"unc={uncertainty:.2f}"
        ]
        if deep.get('force'):
            rationale.append("deep_mode_forced")
            
        d = PolicyDecision(
            ts=time.time(),
            mode='tutor',
            route='tutor_control',
            force_action_name=forced if forced in avail_set else '',
            preferred_action_names=preferred,
            confidence=1.0,
            uncertainty=_clamp(uncertainty),
            rationale=rationale,
            evidence={
                'available': available,
                'policy': policy,
                'action': action,
                'deep_mode': dict(deep)
            }
        )
        return d

    def _action_category(self, action_name: str) -> str:
        if not action_name:
            return 'reasoning'
        a = str(action_name).strip().upper()
        if a in frozenset({'EXPLAIN_SIMPLE', 'GIVE_HINT', 'EXPLAIN_ANALOGY', 'SOCRATIC_QUESTION'}):
            return 'reasoning'
        if a in frozenset({'ASK_STUDENT_TO_TEACH_BACK', 'SUMMARIZE_KEYPOINTS', 'REVIEW_PREREQ', 'SPACED_RECALL'}):
            return 'memory'
        if a in frozenset({'GIVE_EXAMPLE'}):
            return 'retrieval'
        if a in frozenset({'ASK_CHECKPOINT_QUIZ'}):
            return 'tooling'
        return 'reasoning'

    def select_tutor_action(self, obs: Dict[str, Any]) -> PolicyDecision:
        '''
        Strict final tutor action selector.
        Inputs:
        - candidate_action_names: List[str]
        - current_action_name: str (upstream stack output)
        - force_explain, pending_assessment
        - uncertainty, reasoning_confidence, belief_confidence, rag_score
        '''
        sig = self._extract_gate_signals(obs)
        deep = self._deep_reasoning_directive(sig)
        
        uncertainty = _clamp(max(float(sig.get('uncertainty', 0.5)), float(obs.get('uncertainty', 0.5))))
        reasoning_conf = float(obs.get('reasoning_confidence', 0.0))
        belief_conf = float(obs.get('belief_confidence', 0.0))
        rag_score = float(obs.get('rag_score', 0.0))
        
        domain_id = str(obs.get('domain_id', ''))
        concept_id = str(obs.get('concept_id', ''))
        domain_features = obs.get('domain_features') if isinstance(obs.get('domain_features'), dict) else None
        
        blend = self._blend_weights(domain_id, domain_features)
        concept_key = self._concept_key(domain_id, concept_id, domain_features)
        
        w = dict(self.weights)
        
        force_explain = bool(obs.get('force_explain', False))
        pending_assessment = bool(obs.get('pending_assessment', False))
        current_action_name = str(obs.get('current_action_name', '')).strip().upper()
        
        recent_in = obs.get('recent_action_names', [])
        recent_action_names = [str(x).strip().upper() for x in recent_in if str(x).strip()]
        
        candidates_in = obs.get('candidate_action_names', [])
        candidates = [str(a).strip().upper() for a in candidates_in if str(a).strip()]
        
        if not candidates:
            candidates = [current_action_name] if current_action_name else []
        if not candidates:
            candidates = ['EXPLAIN_SIMPLE']
            
        if force_explain and 'EXPLAIN_SIMPLE' not in candidates:
            candidates.append('EXPLAIN_SIMPLE')
            
        # 1. Hard Gate Check
        gate = self._tutor_hard_gate(obs, candidates)
        if bool(gate.get('triggered')):
            selected = str(gate.get('force_action_name', '')).strip().upper()
            if selected not in set(candidates):
                selected = self._pick_nonlecture_action(candidates, [selected]) if selected else candidates[0]
            if self.no_lecture_when_gate and self._is_lecture_action(selected):
                selected = self._pick_nonlecture_action(candidates, [
                    'ASK_CHECKPOINT_QUIZ',
                    'SOCRATIC_QUESTION',
                    'REVIEW_PREREQ'
                ])
                
            d = PolicyDecision(
                ts=time.time(),
                mode='tutor',
                route='tutor_select_hard_gate',
                force_action_name=selected,
                preferred_action_names=[selected],
                confidence=0.95,
                uncertainty=float(_clamp(float(uncertainty))),
                rationale=list(gate.get('rationale', []))[:8],
                evidence={
                    'hard_gate': str(gate.get('gate', '')),
                    'signals': dict(gate.get('signals', {})),
                    'thresholds': dict(gate.get('thresholds', {})),
                    'deep_mode': dict(gate.get('deep', {})),
                    'candidate_action_names': candidates[:16],
                    'current_action_name': current_action_name,
                    'domain_id': domain_id,
                    'domain_n': blend.get('domain_n', 0.0),
                    'global_weight': blend.get('global_weight', 0.0)
                }
            )
            return self._record(d)
            
        # 2. Upstream Decider Policy Hint
        hint = self.decide_tutor(obs)
        forced = str(hint.force_action_name).strip().upper() if hint.force_action_name else ''
        preferred = [str(x).strip().upper() for x in hint.preferred_action_names if str(x).strip()]
        
        if force_explain:
            if uncertainty <= 0.35:
                forced = 'EXPLAIN_SIMPLE'
            if 'EXPLAIN_SIMPLE' in candidates and 'EXPLAIN_SIMPLE' not in preferred:
                preferred = ['EXPLAIN_SIMPLE'] + preferred
                
        if pending_assessment and 'ASK_CHECKPOINT_QUIZ' in candidates:
            preferred = ['ASK_CHECKPOINT_QUIZ'] + preferred
            
        if bool(deep.get('force')):
            preferred = list(deep.get('preferred_actions', [])) + preferred
            
        # 3. Calculate category weights
        channel_scores = {
            'reasoning': w['reasoning'] * (0.7 * reasoning_conf + 0.15 * (1.0 - uncertainty)),
            'memory': w['memory'] * 0.75 * belief_conf,
            'retrieval': w['retrieval'] * 0.75 * rag_score,
            'tooling': w['tooling'] * (0.25 + (0.2 * 1.0 if pending_assessment else 0.0)),
            'clarify': w['clarify'] * 0.8 if uncertainty >= 0.78 else 0.0
        }
        
        if bool(deep.get('force')):
            channel_scores['reasoning'] = float(channel_scores.get('reasoning', 0.0) + 0.22)
            if bool(deep.get('missing_evidence')):
                channel_scores['retrieval'] = float(channel_scores.get('retrieval', 0.0) + 0.18)
                channel_scores['clarify'] = float(channel_scores.get('clarify', 0.0) + 0.08)
                
        guard_level = float(blend.get('guard_level', 0.0))
        if guard_level > 0:
            rc = dict(blend.get('route_counts', {}))
            for rk in list(channel_scores.keys()):
                n_local = float(rc.get(rk, 0.0))
                channel_scores[rk] = float(channel_scores[rk] + float(self.transfer_local_explore_bonus) * guard_level / (1.0 + n_local) ** 0.5)
                
        selected = forced if (forced and forced in candidates) else ''
        if not selected:
            best_name = candidates[0]
            best_score = -1e9
            pref_set = set(preferred)
            
            for cat in candidates:
                name = cat
                cat_group = self._action_category(name)
                s = float(channel_scores.get(cat_group, 0.0))
                s -= float(self._action_penalty(concept_key, name))
                
                if name == current_action_name:
                    s += 0.08
                if name in pref_set:
                    s += 0.1
                if uncertainty >= 0.8 and name in frozenset({'ASK_STUDENT_TO_TEACH_BACK', 'SOCRATIC_QUESTION'}):
                    s += 0.15
                if force_explain and name == 'EXPLAIN_SIMPLE':
                    s += 0.25
                    
                repeat_count = sum(1 for rn in recent_action_names[-4:] if rn == name)
                s -= float(repeat_count * 0.12)
                
                if s > best_score:
                    best_score = s
                    best_name = name
                    
            selected = best_name
        else:
            best_score = 0.95
            
        rationale = [
            f"selected={selected}",
            f"current={current_action_name or '-'}",
            f"unc={uncertainty:.2f}",
            f"r={reasoning_conf:.2f}",
            f"b={belief_conf:.2f}",
            f"rag={rag_score:.2f}",
            f"domain={domain_id or 'general'}",
            f"gw={blend.get('global_weight', 0.0):.2f}"
        ]
        if deep.get('force'):
            rationale.append("deep_mode_forced")
            
        d = PolicyDecision(
            ts=time.time(),
            mode='tutor',
            route='tutor_select',
            force_action_name=selected,
            preferred_action_names=preferred,
            confidence=float(_clamp(best_score)),
            uncertainty=float(uncertainty),
            rationale=rationale[:8],
            evidence={
                'selected_action_name': selected,
                'current_action_name': current_action_name,
                'candidate_action_names': candidates[:16],
                'recent_action_names': recent_action_names[-8:],
                'channel_scores': channel_scores,
                'concept_key': concept_key,
                'action_penalties': {a: self._action_penalty(concept_key, a) for a in candidates},
                'domain_id': domain_id,
                'domain_n': blend.get('domain_n', 0.0),
                'global_weight': blend.get('global_weight', 0.0),
                'guard_level': guard_level,
                'blended_weights': dict(w),
                'deep_mode': dict(deep),
                'signals': dict(sig)
            }
        )
        return self._record(d)

    def replay_offline(self, steps: Optional[int] = None) -> Dict[str, Any]:
        if not steps:
            n = int(self.replay_offline_steps)
        else:
            n = int(steps)
        if n <= 0 or not self.replay_buffer:
            return {
                'steps': 0,
                'applied': 0
            }
        arr = list(self.replay_buffer[-max(1, n):])
        applied = 0
        
        for ev in arr:
            key = str(ev.get('route_or_policy', '')).strip().lower()
            if key not in self.weights:
                continue
            target = _clamp(float(ev.get('target', 0.5)))
            prev = float(self.weights[key])
            lr = float(self.replay_offline_lr)
            self.weights[key] = float(max(0.25, min(2.5, (1.0 - lr) * prev + lr * target)))
            
            dkey = self._domain_key(str(ev.get('domain_id', '')), ev.get('domain_features') if isinstance(ev.get('domain_features'), dict) else None)
            drow = self._domain_bucket(dkey, True)
            if drow:
                dweights = dict(drow.get('weights', {}))
                dprev = float(dweights.get(key, self.weights[key]))
                dweights[key] = float(max(0.25, min(2.5, (1.0 - lr) * dprev + lr * target)))
                drow['weights'] = dweights
                drow['n'] = float(drow.get('n', 0.0)) + 0.25
                drow['last_ts'] = float(time.time())
                self.domain_weights[str(dkey)] = drow
            applied += 1
            
        if applied > 0:
            self._prune_domains()
            self._mark_dirty()
            
        return {
            'steps': int(n),
            'applied': int(applied)
        }

    def learn(self, mode: str, route_or_policy: str, quality: float, reward: float, rubric_delta: Optional[float] = None, retention_delta: Optional[float] = None, domain_id: str = '', concept_id: str = '', action_name: str = '', domain_features: Optional[Dict[str, Any]] = None, train: bool = True, uncertainty: Optional[float] = None) -> None:
        if not route_or_policy:
            return
        key = str(route_or_policy).strip().lower()
        if key not in self.weights:
            return
            
        has_delta = rubric_delta is not None or retention_delta is not None
        q = _clamp(float(quality))
        r = _clamp(0.5 + 0.5 * float(reward))
        rd = 0.0 if rubric_delta is None else float(rubric_delta)
        td = 0.0 if retention_delta is None else float(retention_delta)
        
        rd_u = _clamp(0.5 + rd / (2.0 * max(1e-6, float(os.environ.get('ZEUS_REASONING_RUBRIC_DELTA_SCALE', '0.30')))))
        td_u = _clamp(0.5 + td / (2.0 * max(1e-6, float(os.environ.get('ZEUS_REASONING_RETENTION_DELTA_SCALE', '0.20')))))
        unc = _clamp(float(0.5 if uncertainty is None else uncertainty))
        
        delta_signal = _clamp(0.55 * rd_u + 0.45 * td_u)
        stability = _clamp(1.0 - 0.35 * unc)
        target = _clamp(0.52 * q + 0.2 * r + 0.2 * delta_signal + 0.08 * stability)
        
        replay_row = {
            'ts': float(time.time()),
            'mode': str(mode),
            'route_or_policy': str(key),
            'target': float(target),
            'quality': float(q),
            'reward': float(r),
            'rubric_delta': float(rd),
            'retention_delta': float(td),
            'domain_id': str(domain_id),
            'concept_id': str(concept_id),
            'action_name': str(action_name).strip().upper(),
            'domain_features': dict(domain_features) if domain_features else {}
        }
        
        if not bool(train):
            self.replay_buffer.append(replay_row)
            self.replay_buffer = self.replay_buffer[-self.replay_max:]
            self._dirty_ops += 1
            return
            
        lr = _clamp(float(os.environ.get('ZEUS_REASONING_POLICY_LR', '0.12')), 0.01, 0.35)
        prev = float(self.weights[key])
        self.weights[key] = float(max(0.25, min(2.5, (1.0 - lr) * prev + lr * target)))
        
        dkey = self._domain_key(domain_id, domain_features)
        drow = self._domain_bucket(dkey, True)
        
        if drow:
            dweights = dict(drow.get('weights', {}))
            dprev = float(dweights.get(key, self.weights[key]))
            dlr = _clamp(float(os.environ.get('ZEUS_REASONING_POLICY_DOMAIN_LR', str(lr))), 0.01, 0.5)
            dweights[key] = float(max(0.25, min(2.5, (1.0 - dlr) * dprev + dlr * target)))
            for wk in self.weights.keys():
                if wk not in dweights:
                    dweights[wk] = float(self.weights[wk])
            drow['weights'] = dweights
            
            route_counts = dict(drow.get('route_counts', {}))
            route_counts[key] = float(route_counts.get(key, 0.0)) + 1.0
            for wk in self.weights.keys():
                if wk not in route_counts:
                    route_counts[wk] = 0.0
            drow['route_counts'] = route_counts
            drow['n'] = float(drow.get('n', 0.0)) + 1.0
            drow['last_ts'] = float(time.time())
            
            guard = dict(drow.get('guard', {
                'level': 0.0,
                'bad_streak': 0.0,
                'good_streak': 0.0,
                'last_signal': 0.0
            }))
            
            if bool(self.transfer_guard_enabled) and has_delta:
                signal = float(0.55 * rd + 0.45 * td)
                neg_thr = float(self.transfer_guard_neg_threshold)
                pos_thr = float(self.transfer_guard_pos_threshold)
                bad = float(guard.get('bad_streak', 0.0))
                good = float(guard.get('good_streak', 0.0))
                level = _clamp(float(guard.get('level', 0.0)))
                
                if signal <= neg_thr:
                    bad += 1.0
                    good = 0.0
                elif signal >= pos_thr:
                    good += 1.0
                    bad = 0.0
                else:
                    bad = max(0.0, bad * 0.85)
                    good = max(0.0, good * 0.85)
                    
                if bad >= float(self.transfer_guard_trigger):
                    level = _clamp(level + float(self.transfer_guard_up))
                    bad = max(0.0, (bad - float(self.transfer_guard_trigger)) + 1.0)
                if good >= float(self.transfer_guard_recover):
                    level = _clamp(level - float(self.transfer_guard_down))
                    good = max(0.0, (good - float(self.transfer_guard_recover)) + 1.0)
                    
                guard.update({
                    'level': float(level),
                    'bad_streak': float(bad),
                    'good_streak': float(good),
                    'last_signal': float(signal)
                })
            drow['guard'] = guard
            
            if isinstance(domain_features, dict) and domain_features:
                keep = {}
                for k in ('domain', 'concept_prefix', 'source_group', 'tags'):
                    if k in domain_features:
                        keep[k] = domain_features.get(k)
                drow['features'] = keep
                
            self.domain_weights[str(dkey)] = drow
            
        self._prune_domains()
        
        ema = 0.1
        self.learn_state['updates'] = float(self.learn_state.get('updates', 0.0)) + 1.0
        self.learn_state['quality_ema'] = (1.0 - ema) * float(self.learn_state.get('quality_ema', 0.5)) + ema * float(q)
        self.learn_state['reward_ema'] = (1.0 - ema) * float(self.learn_state.get('reward_ema', 0.0)) + ema * float(r)
        self.learn_state['rubric_delta_ema'] = (1.0 - ema) * float(self.learn_state.get('rubric_delta_ema', 0.0)) + ema * float(rd)
        self.learn_state['retention_delta_ema'] = (1.0 - ema) * float(self.learn_state.get('retention_delta_ema', 0.0)) + ema * float(td)
        
        concept_key = self._concept_key(domain_id, concept_id, domain_features)
        self._update_action_penalty(concept_key, str(action_name), float(q), rubric_delta, retention_delta)
        
        self.replay_buffer.append(replay_row)
        self.replay_buffer = self.replay_buffer[-self.replay_max:]
        
        if int(self.replay_offline_steps) > 0:
            self.replay_offline(self.replay_offline_steps)
            
        self._mark_dirty()

    def payload(self) -> Dict[str, Any]:
        return {
            'weights': dict(self.weights),
            'domain_count': int(len(self.domain_weights)),
            'domain_blend_global_max': float(self.domain_blend_global_max),
            'domain_blend_global_min': float(self.domain_blend_global_min),
            'domain_warmup': float(self.domain_warmup),
            'transfer_guard_enabled': bool(self.transfer_guard_enabled),
            'transfer_guard_max_penalty': float(self.transfer_guard_max_penalty),
            'transfer_local_explore_bonus': float(self.transfer_local_explore_bonus),
            'replay_buffer_size': int(len(self.replay_buffer)),
            'replay_offline_steps': int(self.replay_offline_steps),
            'no_lecture_when_gate': bool(self.no_lecture_when_gate),
            'top_domains': self._top_domains(6),
            'learn_state': dict(self.learn_state),
            'last': asdict(self.last) if self.last is not None else None,
            'history': [asdict(h) for h in self.history[-120:]],
            'profile_id': self.profile_id
        }

    def render_context(self, max_chars: int = 2000) -> str:
        rows = ['REASONING_POLICY_STATE:']
        rows.append('weights ' + ', '.join([f"{k}={float(v):.2f}" for k, v in self.weights.items()]))
        rows.append('domains ' + f"n={int(len(self.domain_weights))} " + f"gw=[{float(self.domain_blend_global_min):.2f},{float(self.domain_blend_global_max):.2f}] " + f"warmup={float(self.domain_warmup):.0f}")
        rows.append('transfer_guard ' + f"enabled={bool(self.transfer_guard_enabled)} " + f"max_penalty={float(self.transfer_guard_max_penalty):.2f} " + f"local_explore={float(self.transfer_local_explore_bonus):.2f}")
        rows.append('replay ' + f"rows={int(len(self.replay_buffer))} " + f"steps={int(self.replay_offline_steps)} " + f"no_lecture_when_gate={bool(self.no_lecture_when_gate)}")
        
        ls = dict(self.learn_state) if self.learn_state else {}
        rows.append('learn ' + f"q_ema={float(ls.get('quality_ema', 0.0)):.2f} " + f"r_ema={float(ls.get('reward_ema', 0.0)):.2f} " + f"rubric_d_ema={float(ls.get('rubric_delta_ema', 0.0)):.3f} " + f"ret_d_ema={float(ls.get('retention_delta_ema', 0.0)):.3f}")
        
        tops = self._top_domains(4)
        if tops:
            parts = []
            for d in tops:
                parts.append(f"{str(d.get('domain', ''))}:n={float(d.get('n', 0.0)):.0f}/gw={float(d.get('global_weight', 0.0)):.2f}/g={float(d.get('guard_level', 0.0)):.2f}")
            rows.append('domain_top ' + ', '.join(parts))
            
        if self.last is not None:
            rows.append(f"last mode={self.last.mode} route={self.last.route} force={self.last.force_action_name or '-'} conf={self.last.confidence:.2f} unc={self.last.uncertainty:.2f}")
            if self.last.rationale:
                rows.append('rationale: ' + ', '.join(self.last.rationale[:6]))
                
        out = '\n'.join(rows)
        return out[:max(120, int(max_chars))]