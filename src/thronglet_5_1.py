"""
thronglet_5_1.py

Planner-first tutoring agent with explicit TutorEnv, beam planner over world actions,
and intrinsic curiosity reward. Builds on the 4.0 kernel but rewires the loop to
OPT -> PLAN -> ACT tutor actions.
"""

import json
import random
import time
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from thronglet_4_0 import (
    ZeusKernel as _ZeusKernel,
    TheoryOfMind,
    Thalamus,
    GlobalWorkspace,
    RuleBasedSpeaker,
    TransitionBuffer,
    IdentityState,
    SalienceSignals,
    BeliefStore,
    Dreamer,
    CortexConsolidator,
)
from planner import BeamPlanner, ActionEmbeddingWorld
from tutor_env import TutorEnv, WORLD_ACTIONS, NUM_WORLD_ACTIONS
from gpssm_world_6_1 import GPSSMWorld


class ZeusKernel(_ZeusKernel):
    def __init__(
        self,
        z_dim: int = 32,
        a_dim: int = 8,
        dataset_size: int = 1,
        sentence_model_path: str = "all-MiniLM-L6-v2",
        language_model_path: Optional[str] = None,
        local_files_only: bool = True,
        device: Optional[str] = None,
        world_type: Optional[str] = None,
    ):
        super().__init__(
            z_dim=z_dim,
            a_dim=a_dim,
            dataset_size=dataset_size,
            sentence_model_path=sentence_model_path,
            language_model_path=language_model_path,
            local_files_only=local_files_only,
            device=device,
        )
        if str(world_type or "").lower() == "gpssm":
            world = GPSSMWorld(
                z_dim=self.z_dim,
                a_dim=self.a_dim,
                device=str(self.device),
            )
            if isinstance(world, nn.Module):
                self.world = world
            else:
                class _WorldWrapper(nn.Module):
                    def __init__(self, impl):
                        super().__init__()
                        self.impl = impl

                    def predict(self, z, a):
                        return self.impl.predict(z, a)

                    def update(self, z, a, z_next):
                        return self.impl.update(z, a, z_next)

                self.world = _WorldWrapper(world)


# ----------------------------- SFT logging -----------------------------


def _clamp(x, lim: float = 5.0):
    return max(-lim, min(lim, float(x)))


def _qvec(vec, ndigits: int = 4, lim: float = 5.0):
    if vec is None:
        return None
    if hasattr(vec, "detach"):
        vec = vec.detach().view(-1).cpu().tolist()
    return [round(_clamp(v, lim), ndigits) for v in vec]


class SFTLoggerV2:
    def __init__(self, path: str = "sft_logs_v2.jsonl"):
        self.path = path

    def log(self, user_text: str, state_summary: str, target_reply: str):
        row = {
            "ts": time.time(),
            "user": user_text,
            "state": state_summary,
            "target": target_reply,
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_prompt(state: str, user: str) -> str:
    return (
        "SYSTEM: You are Thronglet. You must only express what STATE says.\n"
        f"STATE:\n{state}\n"
        f"USER:\n{user}\n"
        "ASSISTANT:\n"
    )


# ----------------------------- World policy -----------------------------


class WorldPolicyNet(nn.Module):
    """
    Policy over WORLD_ACTIONS. Input = [tom_mu, tom_var, signals(5), mastery, step_frac, value_grad].
    """

    def __init__(self, z_dim: int, hidden: int = 128):
        super().__init__()
        in_dim = z_dim * 2 + 5 + 3  # mastery, step_frac, value_grad
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, NUM_WORLD_ACTIONS),
        )

    def forward(self, state_vec: torch.Tensor) -> torch.Tensor:
        return self.net(state_vec)


@dataclass
class WorldBanditStep:
    state_vec: torch.Tensor
    action_id: int
    planner_action_id: int
    ts: float


# ----------------------------- Controller -----------------------------


class ZeusAgentController5:
    def __init__(
        self,
        kernel: ZeusKernel,
        env: TutorEnv,
        planner: Optional[BeamPlanner] = None,
        thalamus: Optional[Thalamus] = None,
        workspace: Optional[GlobalWorkspace] = None,
        speaker: Optional[RuleBasedSpeaker] = None,
        belief_store: Optional[BeliefStore] = None,
        dreamer: Optional[Dreamer] = None,
        consolidator: Optional[CortexConsolidator] = None,
        device: Optional[str] = None,
        log_path: str = "lab_log.jsonl",
    ):
        self.kernel = kernel
        self.env = env
        self.device = torch.device(device or kernel.device or "cpu")
        self.planner = planner or BeamPlanner()
        self.thalamus = thalamus or Thalamus()
        self.workspace = workspace or GlobalWorkspace()
        self.speaker = speaker or RuleBasedSpeaker()
        self.beliefs = belief_store or BeliefStore()
        self.dreamer = dreamer or Dreamer()
        self.consolidator = consolidator or CortexConsolidator()
        self.identity = IdentityState()
        self.sft_logger = SFTLoggerV2()

        self.tom = TheoryOfMind(kernel.z_dim, device=self.device)
        self.buffer = TransitionBuffer(kernel.z_dim, kernel.a_dim)
        self.action_embed_world = ActionEmbeddingWorld(NUM_WORLD_ACTIONS, kernel.a_dim).to(self.device)
        self.world_policy = WorldPolicyNet(kernel.z_dim).to(self.device)
        self.world_policy_opt = torch.optim.Adam(self.world_policy.parameters(), lr=1e-3)
        self.world_policy_imitation_w = 0.1
        self.world_entropy_beta = 0.01
        self.world_reward_ema = 0.0
        self.world_reward_beta = 0.95
        self.pending_steps: List[WorldBanditStep] = []
        self.last_entropy = 0.0
        self.last_rl_loss = 0.0
        self.total_rl_updates = 0
        self.last_value_grad = 0.0

        self.last_action_id_world: Optional[int] = None
        self.last_planner_action_id: Optional[int] = None
        self.last_action_vec: Optional[torch.Tensor] = None
        self._prev_z_ctrl: Optional[torch.Tensor] = None

        self.log_path = log_path
        self._step = 0
        self.dream_every_steps = 6

    # ---------- helpers ----------
    def _clean_field(self, x: str, limit: int = 60) -> str:
        x = " ".join((x or "").replace("\n", " ").split())
        return x[:limit]

    def _belief_delta_blob(self, deltas: List[Dict[str, Any]]) -> str:
        if not deltas:
            return "none"
        parts = []
        for d in deltas[:4]:
            k = self._clean_field(str(d.get("key", "")))
            nv = self._clean_field(str(d.get("new_value", "")))
            conf = float(d.get("confidence", 0.0))
            parts.append(f"{k}=>{nv}(conf={conf:.2f})")
        return ";".join(parts) if parts else "none"

    def _state_summary_v2(
        self,
        episode_id: str,
        step_in_episode: int,
        concept_id: str,
        concept_title: str,
        mastery: float,
        executed_action_id: int,
        planner_action_id: int,
        tom_mu_mean: float,
        tom_var_mean: float,
        signals: SalienceSignals,
        belief_deltas: List[Dict[str, Any]],
        quiz_meta: Dict[str, Any],
        reward_total: float,
        reward_parts: Dict[str, float],
        tom_mu_q: Optional[List[float]],
        tom_var_q: Optional[List[float]],
    ) -> str:
        belief_blob = self._belief_delta_blob(belief_deltas)
        tom_mu_head = (tom_mu_q or [])[:4]
        tom_var_head = (tom_var_q or [])[:4]
        tom_mu_norm = float(torch.norm(self.tom.mu.detach()).item()) if self.tom.mu is not None else 0.0
        tom_var_norm = float(torch.norm(self.tom.var.detach()).item()) if self.tom.var is not None else 0.0
        tom_hash = "none"
        try:
            h = hashlib.sha1()
            if tom_mu_q is not None:
                h.update(json.dumps(tom_mu_q).encode("utf-8"))
            if tom_var_q is not None:
                h.update(json.dumps(tom_var_q).encode("utf-8"))
            tom_hash = h.hexdigest()[:8]
        except Exception:
            pass
        quiz_asked = "asked" if quiz_meta.get("asked") else "not_asked"
        quiz_correct = quiz_meta.get("correct", "NA")
        qlat = quiz_meta.get("latency", "NA")
        quiz_latency = f"{float(qlat):.4f}" if isinstance(qlat, (int, float)) else qlat
        attempts = quiz_meta.get("attempts", "NA")
        return (
            f"STATE v5.1 | "
            f"action={executed_action_id}:{WORLD_ACTIONS[executed_action_id] if 0 <= executed_action_id < NUM_WORLD_ACTIONS else 'UNKNOWN'} "
            f"(planner={planner_action_id}) | "
            f"tom_mu_norm={tom_mu_norm:.2f} tom_var_norm={tom_var_norm:.2f} | "
            f"tom_mu_head={tom_mu_head} | tom_var_head={tom_var_head} | "
            f"tom_hash={tom_hash} | "
            f"signals sal={signals.salience:.4f} surp={signals.surprise:.4f} unc={signals.uncertainty:.4f} nov={signals.novelty:.4f} maxsim={signals.max_sim:.4f} value_grad={self.last_value_grad:.4f} | "
            f"belief_deltas={belief_blob} | "
            f"quiz={quiz_asked} quiz_correct={quiz_correct} quiz_latency={quiz_latency} attempts={attempts} | "
            f"reward_total={reward_total:.4f} reward_parts=acc_gain:{reward_parts.get('acc_gain',0.0):.4f} "
            f"quiz:{reward_parts.get('quiz',0.0):.4f} speed:{reward_parts.get('speed',0.0):.4f} "
            f"stuck:{reward_parts.get('stuck',0.0):.4f} ineffective:{reward_parts.get('ineffective',0.0):.4f} "
            f"curiosity:{reward_parts.get('curiosity',0.0):.4f}"
        )

    def _build_world_state_vec(
        self,
        signals: SalienceSignals,
        mastery_scalar: float,
        step_frac: float,
    ) -> torch.Tensor:
        tom_mu = self.tom.mu.detach().view(-1).to(self.device)
        tom_var = self.tom.var.detach().view(-1).to(self.device)
        sig = torch.tensor(
            [signals.salience, signals.surprise, signals.uncertainty, signals.novelty, signals.max_sim],
            device=self.device,
            dtype=torch.float32,
        )
        extra = torch.tensor([mastery_scalar, step_frac, self.last_value_grad], device=self.device, dtype=torch.float32)
        state_vec = torch.cat([tom_mu, tom_var, sig, extra], dim=0).to(dtype=torch.float32)
        return state_vec

    def world_rl_record(self, state_vec: torch.Tensor, action_id: int, planner_action_id: int):
        step = WorldBanditStep(
            state_vec=state_vec.detach().to("cpu"),
            action_id=int(action_id),
            planner_action_id=int(planner_action_id),
            ts=time.time(),
        )
        self.pending_steps.append(step)
        if len(self.pending_steps) > 32:
            self.pending_steps = self.pending_steps[-32:]

    def world_rl_apply_reward(self, reward: float) -> Optional[Dict[str, Any]]:
        if not self.pending_steps:
            return None
        step = self.pending_steps.pop(0)
        r = float(reward)
        if self.total_rl_updates == 0:
            self.world_reward_ema = r
        else:
            self.world_reward_ema = self.world_reward_beta * self.world_reward_ema + (1.0 - self.world_reward_beta) * r
        baseline = float(self.world_reward_ema)
        adv = r - baseline

        state_vec = step.state_vec.to(self.device).view(1, -1)
        logits = self.world_policy(state_vec)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(torch.tensor(step.action_id, device=self.device))
        entropy = dist.entropy().mean()
        imitation_loss = torch.nn.functional.cross_entropy(
            logits, torch.tensor([step.planner_action_id], device=self.device)
        )
        loss = -(logp * adv) - self.world_entropy_beta * entropy + self.world_policy_imitation_w * imitation_loss

        self.world_policy_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.world_policy.parameters(), max_norm=1.0)
        self.world_policy_opt.step()

        self.last_entropy = float(entropy.item())
        self.last_rl_loss = float(loss.item())
        self.total_rl_updates += 1

        return {
            "loss": self.last_rl_loss,
            "entropy": self.last_entropy,
            "advantage": float(adv),
            "baseline": float(baseline),
            "reward": r,
            "planner_action_id": int(step.planner_action_id),
        }

    def _value_gradient(self, z: torch.Tensor) -> float:
        z_req = z.detach().clone().to(self.device).requires_grad_(True)
        v = self.kernel.value(z_req.view(1, -1)).mean()
        v.backward()
        if z_req.grad is None:
            return 0.0
        return float(z_req.grad.norm().item())

    # ---------- main tutoring loop ----------
    def tutor_step(
        self,
        student_text: str,
        latency_sec: Optional[float] = None,
        epsilon: float = 0.05,
    ) -> Dict[str, Any]:
        self._step += 1
        latency_sec = latency_sec if latency_sec is not None else 1.5

        reward_info = self.env.consume_student_turn(student_text, latency_sec=latency_sec)
        reward_total = float(reward_info.get("reward_total", 0.0))
        policy_debug = self.world_rl_apply_reward(reward_total)

        with torch.no_grad():
            user_z = self.kernel.encoder(student_text).detach().view(-1).to(self.device)
        self.tom.update(user_z)
        self.identity.log({
            "type": "tom_update",
            "t": time.time(),
            "tom_mu_mean": float(self.tom.mu.mean().item()),
            "tom_var_mean": float(self.tom.var.mean().item()),
        })

        if self._prev_z_ctrl is not None and self.last_action_vec is not None:
            self.kernel.world.update(self._prev_z_ctrl, self.last_action_vec, user_z)
            mu, var = self.kernel.world.predict(self._prev_z_ctrl, self.last_action_vec)
            self.kernel.value.train_step(mu.detach(), (-var.mean()).detach())
            self.buffer.add(self._prev_z_ctrl, self.last_action_vec, user_z)
        self._prev_z_ctrl = user_z.detach()

        signals = self.thalamus.compute(
            text=student_text,
            z=user_z,
            mu=None,
            var=None,
            episodic_memory=self.kernel.memory,
            device=self.device,
        )
        self.last_value_grad = self._value_gradient(user_z)

        mastery_scalar = float(self.env.mastery_snapshot.get(self.env.current_concept_id, 0.0))
        step_frac = self.env.step_in_episode / max(1, self.env.curriculum.max_steps_per_episode)
        state_vec = self._build_world_state_vec(signals, mastery_scalar, step_frac)

        plan = self.planner.choose_action(user_z, self.kernel, self.action_embed_world, tom_mu=self.tom.mu, tom_var=self.tom.var, mastery_scalar=mastery_scalar)
        executed_action_id = plan.action_id
        if random.random() < float(epsilon):
            executed_action_id = random.randint(0, NUM_WORLD_ACTIONS - 1)
        self.last_planner_action_id = int(plan.action_id)

        aid_tensor = torch.tensor(executed_action_id, device=self.device, dtype=torch.long)
        action_vec = self.action_embed_world(aid_tensor).view(-1)
        baseline_unc = 0.0
        unc_after = 0.0
        with torch.no_grad():
            mu_noop, var_noop = self.kernel.world.predict(user_z, self.action_embed_world.noop(self.device))
            _, var_action = self.kernel.world.predict(user_z, action_vec)
            baseline_unc = float(var_noop.mean().item())
            unc_after = float(var_action.mean().item())
        info_gain = max(0.0, baseline_unc - unc_after)

        apply_info = self.env.apply_tutor_action(
            executed_action_id,
            planner_action_id=self.last_planner_action_id,
            info_gain=info_gain,
        )
        tutor_message = apply_info.get("tutor_message", "")
        self.last_action_id_world = int(executed_action_id)
        self.last_action_vec = action_vec.detach()
        self.world_rl_record(state_vec, executed_action_id, self.last_planner_action_id)

        belief_deltas = self.beliefs.update_from_text(student_text)
        tom_mu_mean = float(self.tom.mu.mean().item())
        tom_var_mean = float(self.tom.var.mean().item())
        tom_mu_q = _qvec(self.tom.mu)
        tom_var_q = _qvec(self.tom.var)
        quiz_meta = {
            "asked": self.env.last_quiz_result is not None,
            "correct": int(self.env.last_quiz_result.correct) if self.env.last_quiz_result is not None else "NA",
            "latency": float(self.env.last_quiz_result.latency_sec) if self.env.last_quiz_result is not None else "NA",
            "attempts": int(self.env.last_quiz_result.attempt_count) if self.env.last_quiz_result is not None else "NA",
        }
        state_summary = self._state_summary_v2(
            episode_id=self.env.episode_id,
            step_in_episode=self.env.step_in_episode,
            concept_id=self.env.current_concept_id,
            concept_title=self.env.curriculum.get_concept(self.env.current_concept_id).title if self.env.curriculum.get_concept(self.env.current_concept_id) else "",
            mastery=mastery_scalar,
            executed_action_id=executed_action_id,
            planner_action_id=self.last_planner_action_id,
            tom_mu_mean=tom_mu_mean,
            tom_var_mean=tom_var_mean,
            signals=signals,
            belief_deltas=belief_deltas,
            quiz_meta=quiz_meta,
            reward_total=reward_total,
            reward_parts=self.env.last_reward_components,
            tom_mu_q=tom_mu_q,
            tom_var_q=tom_var_q,
        )

        dream_stats = {"did_replay": False}
        if self._step % self.dream_every_steps == 0:
            dream_stats = self.dreamer.tick(self.kernel, self.buffer)
            if dream_stats.get("did_replay"):
                self.identity.log({"type": "dream_replay", "t": time.time(), **dream_stats})
        cons_stats = self.consolidator.tick(self.kernel, self.identity)
        log_row = {
            "t": time.time(),
            "step": self._step,
            "episode_id": self.env.episode_id,
            "type": "tutor_step",
            "env_obs": self.env._obs(student_text).to_dict(),
            "executed_world_action_id": executed_action_id,
            "executed_world_action_name": WORLD_ACTIONS[executed_action_id],
            "planner_world_action_id": int(self.last_planner_action_id),
            "planner_world_action_name": WORLD_ACTIONS[self.last_planner_action_id],
            "reward_total": reward_total,
            "reward_components": dict(self.env.last_reward_components),
            "signals": {
                "salience": signals.salience,
                "surprise": signals.surprise,
                "uncertainty": signals.uncertainty,
                "novelty": signals.novelty,
                "max_sim": signals.max_sim,
            },
            "tom_mu_mean": tom_mu_mean,
            "tom_var_mean": tom_var_mean,
            "tom_mu": tom_mu_q,
            "tom_var": tom_var_q,
            "belief_deltas": belief_deltas,
            "state_summary": state_summary,
            "tutor_message": tutor_message,
            "student_response": student_text,
            "state_vec": state_vec.detach().cpu().tolist(),
            "policy_debug": policy_debug,
            "did_replay": dream_stats.get("did_replay", False),
            "did_consolidate": cons_stats.get("did_consolidate", False),
            "info_gain": info_gain,
            "value_grad": self.last_value_grad,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_row, ensure_ascii=False) + "\n")

        try:
            self.sft_logger.log(user_text=student_text, state_summary=state_summary, target_reply=tutor_message)
        except Exception:
            pass

        return log_row


__all__ = [
    "ZeusAgentController5",
    "WorldPolicyNet",
    "WorldBanditStep",
    "build_prompt",
]
