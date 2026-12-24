"""
Knowledge Graph provider for Thronglet 6.1.
Parses artifacts from knowledge_graph_pipeline_3_0.py outputs with safe fallbacks.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import List, Optional, Dict, Any

from contracts_6_1 import EvidenceSnippet, KGContext, BloomLevel, StudentProfile

log = logging.getLogger(__name__)


class KGProvider:
    def get_context(
        self,
        concept_id: str,
        bloom_target: BloomLevel,
        student_profile: StudentProfile,
        last_student_text: str,
        k_evidence: int = 3,
        k_prereqs: int = 2,
        k_neighbors: int = 3,
    ) -> KGContext:
        raise NotImplementedError


class FileKGProvider(KGProvider):
    """
    Loads ranked chunks/summary/graph edges from a directory.
    Expected files (best effort):
      - tutor_ready.json (preferred per-concept data)
      - ranked_chunks.txt or ranked_chunks.json
      - ranked_summary.txt (global fallback)
      - graph_edges.json (optional)
    """

    def __init__(self, base_dir: str):
        self.base_dir = os.path.abspath(str(base_dir or "."))
        self._tutor_ready: Optional[Dict[str, Dict]] = None
        self._schema: Optional[str] = None
        self._simple_concepts: Optional[Dict[str, Dict]] = None
        self._kgpack_manifest: Optional[Dict[str, Any]] = None
        self._worked_example_search_done: bool = False
        self._worked_example_manifest: Optional[Dict[str, Any]] = None
        self._worked_examples_by_id: Optional[Dict[str, Dict[str, Any]]] = None
        self._worked_example_concept_index: Optional[Dict[str, List[str]]] = None
        self._worked_example_pack_dir: Optional[str] = None

    def _reset_cache(self) -> None:
        self._tutor_ready = None
        self._schema = None
        self._simple_concepts = None
        self._kgpack_manifest = None
        self._worked_example_search_done = False
        self._worked_example_manifest = None
        self._worked_examples_by_id = None
        self._worked_example_concept_index = None
        self._worked_example_pack_dir = None

    def status(self) -> Dict[str, Any]:
        _ = self._load_tutor_ready()
        _ = self._load_worked_example_pack()
        concepts = 0
        if self._schema == "simple" and self._simple_concepts:
            concepts = len(self._simple_concepts)
        elif self._schema == "pipeline" and self._tutor_ready:
            concepts = len(self._tutor_ready)
        return {
            "base_dir": self.base_dir,
            "schema": self._schema,
            "concepts": concepts,
            "tutor_ready_exists": self._first_existing_path("tutor_ready.json") is not None,
            "plan_exists": self._first_existing_path("kg2_curriculum_plan.json") is not None,
            "kgpack_exists": self._first_existing_path(os.path.join("KGPack", "manifest.json")) is not None,
            "worked_example_pack_exists": bool(self._worked_example_pack_dir),
            "worked_examples": len(self._worked_examples_by_id or {}),
        }

    def set_base_dir(self, base_dir: str) -> Dict[str, Any]:
        target = os.path.abspath(str(base_dir or "."))
        self.base_dir = target
        self._reset_cache()
        return self.status()

    def _candidate_paths(self, rel_path: str) -> List[str]:
        p = str(rel_path or "").strip()
        if not p:
            return []
        if os.path.isabs(p):
            return [p]
        base = os.path.abspath(self.base_dir)
        out = [os.path.join(base, p)]
        hm = os.path.join(base, "Hive_Mind", p)
        if hm not in out:
            out.append(hm)
        return out

    def _first_existing_path(self, rel_path: str) -> Optional[str]:
        for p in self._candidate_paths(rel_path):
            if os.path.exists(p):
                return p
        return None

    def _read_text(self, fname: str) -> str:
        path = self._first_existing_path(fname)
        if not path:
            return ""
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as exc:
            log.warning("could not read %s: %s", path, exc)
            return ""

    def load_kgpack_index(self) -> Optional[Dict[str, Any]]:
        if self._kgpack_manifest is not None:
            return self._kgpack_manifest
        path = self._first_existing_path(os.path.join("KGPack", "manifest.json"))
        if not path:
            self._kgpack_manifest = None
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                self._kgpack_manifest = json.load(f)
        except Exception as exc:
            log.warning("failed to load KGPack manifest: %s", exc)
            self._kgpack_manifest = None
        return self._kgpack_manifest

    def _norm_path(self, path: str) -> str:
        try:
            return os.path.normcase(os.path.abspath(str(path or "")))
        except Exception:
            return ""

    def _candidate_worked_example_dirs(self) -> List[str]:
        roots: List[str] = []
        for env_key in ("ZEUS_WORKED_EXAMPLES_DIR", "THRONGLET_WORKED_EXAMPLES_DIR"):
            val = str(os.environ.get(env_key, "") or "").strip()
            if val:
                roots.append(val)
        base = os.path.abspath(self.base_dir)
        roots.append(base)
        roots.append(os.path.join(base, "WorkedExamplePack"))

        parent = os.path.dirname(base)
        if parent:
            roots.append(parent)
        hive_dir = os.path.join(base, "Hive_Mind")
        if hive_dir:
            roots.append(hive_dir)

        out: List[str] = []

        def _add_dir(path: str) -> None:
            p = os.path.abspath(str(path or ""))
            if p and os.path.isdir(p) and p not in out:
                out.append(p)

        for root in roots:
            _add_dir(root)
            if not os.path.isdir(root):
                continue
            try:
                for name in os.listdir(root):
                    _add_dir(os.path.join(root, name))
            except Exception:
                continue
        return out

    def _load_worked_example_pack(self) -> Optional[Dict[str, Any]]:
        if self._worked_example_search_done:
            return self._worked_example_manifest
        self._worked_example_search_done = True
        self._worked_example_manifest = None
        self._worked_examples_by_id = None
        self._worked_example_concept_index = None
        self._worked_example_pack_dir = None

        base_norm = self._norm_path(self.base_dir)
        candidates: List[tuple] = []

        for pack_dir in self._candidate_worked_example_dirs():
            manifest_path = os.path.join(pack_dir, "manifest.json")
            if not os.path.exists(manifest_path):
                continue
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception as exc:
                log.warning("failed to read worked example manifest %s: %s", manifest_path, exc)
                continue
            schema = str(manifest.get("schema") or "").strip().lower()
            if schema != "worked_example_pack/v1":
                continue
            score = 0
            theory_ref = self._norm_path(str(manifest.get("theory_pack_ref") or ""))
            if theory_ref and theory_ref == base_norm:
                score += 100
            pack_name = os.path.basename(pack_dir).lower()
            if "example" in pack_name or "worked" in pack_name:
                score += 10
            candidates.append((score, pack_dir, manifest))

        if not candidates:
            return None

        candidates.sort(key=lambda item: (-int(item[0]), str(item[1]).lower()))
        if len(candidates) > 1 and int(candidates[0][0]) <= 0:
            return None

        _score, pack_dir, manifest = candidates[0]
        artifacts = dict(manifest.get("artifacts") or {})
        examples_rel = str(artifacts.get("examples") or "examples.jsonl")
        concept_index_rel = str(
            artifacts.get("concept_to_examples") or os.path.join("indexes", "concept_to_examples.json")
        )
        examples_path = os.path.join(pack_dir, examples_rel)
        concept_index_path = os.path.join(pack_dir, concept_index_rel)

        examples_by_id: Dict[str, Dict[str, Any]] = {}
        try:
            with open(examples_path, "r", encoding="utf-8") as f:
                for raw in f:
                    line = str(raw or "").strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        continue
                    eid = str(row.get("example_id") or "").strip()
                    if eid:
                        examples_by_id[eid] = row
        except Exception as exc:
            log.warning("failed to load worked examples from %s: %s", examples_path, exc)
            return None

        concept_index: Dict[str, List[str]] = {}
        try:
            with open(concept_index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for key, value in data.items():
                    if not isinstance(value, list):
                        continue
                    ids = [str(x).strip() for x in value if str(x).strip()]
                    if ids:
                        concept_index[str(key)] = ids
        except Exception as exc:
            log.warning("failed to load concept_to_examples index from %s: %s", concept_index_path, exc)

        self._worked_example_manifest = manifest
        self._worked_examples_by_id = examples_by_id
        self._worked_example_concept_index = concept_index
        self._worked_example_pack_dir = pack_dir
        return manifest

    def _norm_lookup_key(self, text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(text or "").lower()).strip()

    def _format_worked_example(self, row: Dict[str, Any]) -> str:
        title = str(row.get("title") or row.get("problem_type") or row.get("example_id") or "Worked example").strip()
        goal = re.sub(r"\s+", " ", str(row.get("goal") or "").strip())
        statement = re.sub(r"\s+", " ", str(row.get("statement_text") or "").strip())
        final_answer = re.sub(
            r"\s+",
            " ",
            str(row.get("final_answer_latex") or row.get("final_answer_text") or "").strip(),
        )
        key_equations = [str(x).strip() for x in list(row.get("key_equations") or []) if str(x).strip()]
        solution_steps = list(row.get("solution_steps") or [])
        key_step = ""
        if solution_steps and isinstance(solution_steps[0], dict):
            key_step = re.sub(r"\s+", " ", str(solution_steps[0].get("text") or "").strip())
        source_pdf = os.path.basename(str(row.get("source_pdf") or "").strip())

        parts = [title]
        if goal:
            parts.append(f"Goal: {goal[:180]}")
        elif statement:
            parts.append(f"Problem: {statement[:180]}")
        if key_step:
            parts.append(f"Key step: {key_step[:220]}")
        elif key_equations:
            parts.append(f"Key equation: {key_equations[0][:180]}")
        if final_answer:
            parts.append(f"Answer: {final_answer[:180]}")
        if source_pdf:
            parts.append(f"Source: {source_pdf}")
        return " | ".join([p for p in parts if p]).strip()

    def _lookup_worked_examples(
        self,
        concept_id: str,
        concept_title: str,
        concept_aliases: List[str],
        limit: int = 3,
    ) -> List[str]:
        _ = self._load_worked_example_pack()
        if not self._worked_examples_by_id:
            return []

        example_ids: List[str] = []
        seen = set()

        def _add_id(example_id: str) -> None:
            eid = str(example_id or "").strip()
            if eid and eid not in seen and eid in self._worked_examples_by_id:
                seen.add(eid)
                example_ids.append(eid)

        raw_keys = [concept_id] + list(concept_aliases or []) + [concept_title]
        concept_index = self._worked_example_concept_index or {}
        for raw_key in raw_keys:
            key = str(raw_key or "").strip()
            if not key:
                continue
            for eid in concept_index.get(key, []):
                _add_id(eid)

        if not example_ids:
            target_keys = {self._norm_lookup_key(x) for x in raw_keys if self._norm_lookup_key(x)}
            for eid, row in (self._worked_examples_by_id or {}).items():
                refs = [self._norm_lookup_key(x) for x in list(row.get("concept_refs") or []) if self._norm_lookup_key(x)]
                if target_keys.intersection(refs):
                    _add_id(eid)

        if not example_ids:
            target_terms = {
                self._norm_lookup_key(x)
                for x in raw_keys
                if len(self._norm_lookup_key(x)) >= 4
            }
            for eid, row in (self._worked_examples_by_id or {}).items():
                blob = " ".join(
                    [
                        str(row.get("title") or ""),
                        str(row.get("problem_type") or ""),
                        str(row.get("statement_text") or ""),
                        str(row.get("goal") or ""),
                    ]
                )
                blob_key = self._norm_lookup_key(blob)
                if not blob_key:
                    continue
                if any(term in blob_key for term in target_terms):
                    _add_id(eid)

        rendered: List[str] = []
        for eid in example_ids[: max(1, int(limit))]:
            row = self._worked_examples_by_id.get(eid) or {}
            text = self._format_worked_example(row)
            if text:
                rendered.append(text)
        return rendered[: max(1, int(limit))]

    def _load_chunks(self) -> List[EvidenceSnippet]:
        txt_path = self._first_existing_path("ranked_chunks.txt")
        json_path = self._first_existing_path("ranked_chunks.json")
        snippets: List[EvidenceSnippet] = []
        try:
            if json_path and os.path.exists(json_path):
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("chunks"), list):
                    arr = data.get("chunks") or []
                else:
                    arr = data
                for it in arr:
                    text = str(it.get("text", ""))
                    snippets.append(
                        EvidenceSnippet(
                            text=text,
                            score=float(it.get("score", 0.0)),
                            source=it.get("source"),
                            tags=self._infer_evidence_tags(text),
                            domain_tags=list(it.get("domain_tags") or []),
                            embedding=self._extract_embedding(it),
                        )
                    )
            elif txt_path and os.path.exists(txt_path):
                with open(txt_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        snippets.append(
                            EvidenceSnippet(
                                text=line,
                                score=0.0,
                                tags=self._infer_evidence_tags(line),
                                domain_tags=[],
                                embedding=None,
                            )
                        )
        except Exception as exc:
            log.warning("failed to load ranked chunks: %s", exc)
        return snippets

    def _load_tutor_ready(self) -> Optional[Dict[str, Dict]]:
        if self._schema == "simple" and self._simple_concepts is not None:
            return None
        if self._schema == "pipeline" and self._tutor_ready is not None:
            return self._tutor_ready
        path = self._first_existing_path("tutor_ready.json")
        if path:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "concepts" in data and isinstance(data["concepts"], dict):
                    self._simple_concepts = data["concepts"]
                    self._schema = "simple"
                    self._tutor_ready = None
                    return None
                concept_map: Dict[str, Dict] = {}
                if isinstance(data, dict) and "concept_universe" in data:
                    for cid, info in (data.get("concept_universe") or {}).items():
                        concept_map[str(cid)] = info
                elif isinstance(data, list):
                    for item in data:
                        cid = item.get("concept_id") or item.get("id")
                        if cid:
                            concept_map[str(cid)] = item
                self._tutor_ready = concept_map or None
                self._schema = "pipeline" if self._tutor_ready else None
                self._simple_concepts = None
                return self._tutor_ready
            except Exception as exc:
                log.warning("failed to load tutor_ready.json: %s", exc)

        # Fallback: build simple schema directly from kg2 curriculum plan.
        plan_path = self._first_existing_path("kg2_curriculum_plan.json")
        if plan_path:
            try:
                with open(plan_path, "r", encoding="utf-8") as f:
                    plan = json.load(f)
                concepts = self._build_simple_from_kg2_plan(plan)
                if concepts:
                    self._simple_concepts = concepts
                    self._schema = "simple"
                    self._tutor_ready = None
                    return None
            except Exception as exc:
                log.warning("failed to load kg2_curriculum_plan.json: %s", exc)

        self._tutor_ready = None
        self._simple_concepts = None
        self._schema = None
        return None

    def _build_simple_from_kg2_plan(self, data: Any) -> Optional[Dict[str, Dict]]:
        if not isinstance(data, dict):
            return None
        rows = data.get("items")
        if not isinstance(rows, list):
            return None

        def _nk(text: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", str(text or "").lower()).strip()

        concepts: Dict[str, Dict] = {}
        ordered: List[str] = []
        name_to_cid: Dict[str, str] = {}
        used = set()

        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            cid = str(row.get("concept_id") or f"c{i}").strip()
            if not cid:
                cid = f"c{i}"
            if cid in used:
                cid = f"{cid}_{i}"
            used.add(cid)
            ordered.append(cid)
            why = str(row.get("why") or "").strip()
            eqs = [str(x).strip() for x in list(row.get("canonical_equations") or []) if str(x).strip()]
            if not eqs:
                eqs = [str(x).strip() for x in list(row.get("key_equations") or []) if str(x).strip()]
            claims: List[str] = []
            if why and (not self._is_low_evidence_claim(why)):
                claims.append(why)
            claims.extend([f"Core equation: {eq}" for eq in eqs[:4]])
            if not claims:
                claims.append(f"{name}: foundational concept in this curriculum.")
            evidence: List[Dict[str, Any]] = []
            if why and (not self._is_low_evidence_claim(why)):
                evidence.append({"text": why, "score": 0.90, "domain_tags": ["summary"]})
            for eq in eqs[:6]:
                evidence.append({"text": eq, "score": 0.88, "domain_tags": ["equation"]})
            concepts[cid] = {
                "name": name,
                "definition": why,
                "key_claims": claims[:6],
                "evidence": evidence[:8],
                "canonical_equations": eqs[:6],
                "prereqs": list(row.get("prerequisites") or []),
                "neighbors": [],
                "rank": int(row.get("global_order") or row.get("priority_rank") or i + 1),
                "importance_score": float(max(0.0, 1000.0 - float(row.get("global_order") or i + 1))),
                "summary": why,
                "aliases": [name],
                "domain": str(row.get("doc") or ""),
                "domain_tags": [str(row.get("doc") or "")] if str(row.get("doc") or "").strip() else [],
                "bloom_start": str(row.get("bloom_start") or "understand"),
                "metrics": {"total_connections": float(max(0.0, 1000.0 - float(row.get("global_order") or i + 1)))},
            }
            nk = _nk(name)
            if nk and nk not in name_to_cid:
                name_to_cid[nk] = cid

        for i, cid in enumerate(ordered):
            node = concepts.get(cid)
            if not node:
                continue
            prereqs_resolved = []
            for p in list(node.get("prereqs") or []):
                ps = str(p).strip()
                if not ps:
                    continue
                pid = name_to_cid.get(_nk(ps), "")
                if pid:
                    prereqs_resolved.append({"id": pid, "name": ps})
                else:
                    prereqs_resolved.append({"id": ps, "name": ps})
            node["prereqs"] = prereqs_resolved
            neigh = []
            if i > 0:
                prev = ordered[i - 1]
                neigh.append({"id": prev, "name": str(concepts.get(prev, {}).get("name") or prev)})
            if i + 1 < len(ordered):
                nxt = ordered[i + 1]
                neigh.append({"id": nxt, "name": str(concepts.get(nxt, {}).get("name") or nxt)})
            node["neighbors"] = neigh
        return concepts or None

    def _parse_definition_and_claims(self, summary: str):
        definition = ""
        claims: List[str] = []
        for line in summary.splitlines():
            l = line.strip()
            if not l:
                continue
            if l.lower().startswith("definition"):
                definition = l.split(":", 1)[1].strip() if ":" in l else l
            elif l.startswith("-") or l.startswith("*"):
                claims.append(l.lstrip("-* ").strip())
            elif len(claims) < 5:
                claims.append(l)
        if not definition and claims:
            definition = claims[0]
        return definition, claims

    def _infer_aliases(self, title: str) -> List[str]:
        if not title:
            return []
        raw = re.split(r"[/:\\-]", title)
        out = []
        for r in raw:
            s = r.strip()
            if len(s) >= 3 and s.lower() != title.lower():
                out.append(s)
        # acronyms (first letters)
        parts = re.findall(r"[A-Za-z]+", title)
        if len(parts) >= 2:
            ac = "".join(p[0].upper() for p in parts if p)
            if 2 <= len(ac) <= 6:
                out.append(ac)
        uniq = []
        for a in out:
            if a not in uniq:
                uniq.append(a)
        return uniq

    def _infer_evidence_tags(self, text: str) -> List[str]:
        tags = []
        low = (text or "").lower()
        if low.startswith("definition") or "is defined as" in low or "we define" in low:
            tags.append("definition")
        if "example" in low:
            tags.append("example")
        if "theorem" in low:
            tags.append("theorem")
        if "lemma" in low:
            tags.append("lemma")
        if "proof" in low:
            tags.append("proof")
        return tags

    def _extract_embedding(self, obj) -> Optional[List[float]]:
        if not isinstance(obj, dict):
            return None
        emb = obj.get("embedding")
        if emb is None:
            emb = obj.get("emb")
        if emb is None:
            emb = obj.get("vector")
        if not isinstance(emb, list):
            return None
        out: List[float] = []
        for v in emb:
            if isinstance(v, (int, float)):
                out.append(float(v))
            else:
                return None
        return out or None

    def _is_low_evidence_claim(self, text: str) -> bool:
        t = str(text or "").strip()
        if not t:
            return True
        if len(t) < 18:
            return True
        if "cid:" in t.lower():
            return True
        alpha = len(re.findall(r"[A-Za-z]", t))
        if alpha < 8:
            return True
        if len(re.findall(r"[A-Za-z]{4,}", t)) < 2 and not re.search(r"[=<>+\-*/\^]", t):
            return True
        return False

    def _load_graph_edges(self) -> List[tuple]:
        path = self._first_existing_path("graph_edges.json")
        edges = []
        if not path or not os.path.exists(path):
            return edges
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("edges"), list):
                arr = data.get("edges") or []
            else:
                arr = data
            for e in arr:
                u = e.get("source") or e.get("u")
                v = e.get("target") or e.get("v")
                if u and v:
                    edges.append((str(u), str(v)))
        except Exception as exc:
            log.warning("failed to parse graph_edges: %s", exc)
        return edges

    def _infer_prereqs(self, concept_id: str, edges: List[tuple], claims: List[str], k: int) -> List[str]:
        prereqs = [v for u, v in edges if u == concept_id][:k]
        if prereqs:
            return prereqs
        # fallback: pick keywords from claims
        words = re.findall(r"[A-Za-z]{5,}", " ".join(claims))[:k]
        return words[:k]

    def _infer_neighbors(self, concept_id: str, edges: List[tuple], k: int) -> List[str]:
        nbrs = [u for u, v in edges if v == concept_id] + [v for u, v in edges if u == concept_id]
        uniq = []
        for n in nbrs:
            if n not in uniq:
                uniq.append(n)
        return uniq[:k]

    def _uniq_k(self, items: List[str], k: int) -> List[str]:
        uniq = []
        for it in items:
            if it not in uniq:
                uniq.append(it)
            if len(uniq) >= k:
                break
        return uniq[:k]

    def _get_simple_context(
        self,
        concept_id: str,
        k_evidence: int,
        k_prereqs: int,
        k_neighbors: int,
    ) -> Optional[KGContext]:
        if self._schema != "simple" or not self._simple_concepts:
            return None
        c = self._simple_concepts.get(concept_id)
        if not c:
            return None
        definition = str(c.get("definition", "") or "")
        key_claims = [str(x).strip() for x in list(c.get("key_claims") or []) if str(x).strip()]
        key_claims = [x for x in key_claims if not self._is_low_evidence_claim(x)]
        canon_eqs = [str(x).strip() for x in list(c.get("canonical_equations") or []) if str(x).strip()]
        for eq in canon_eqs[:4]:
            cl = f"Core equation: {eq}"
            if cl not in key_claims:
                key_claims.append(cl)
        ev_list = c.get("evidence") or []
        evidence = []
        for e in ev_list:
            if isinstance(e, dict):
                txt = str(e.get("text", ""))
                if not txt:
                    continue
                evidence.append(
                    EvidenceSnippet(
                        text=txt,
                        score=float(e.get("score", 0.0) or 0.0),
                        tags=self._infer_evidence_tags(txt),
                        domain_tags=list(e.get("domain_tags") or []),
                        embedding=self._extract_embedding(e),
                    )
                )
            elif isinstance(e, str) and e.strip():
                evidence.append(
                    EvidenceSnippet(
                        text=e.strip(),
                        score=0.0,
                        tags=self._infer_evidence_tags(e),
                        domain_tags=[],
                        embedding=None,
                    )
                )
        prereqs = []
        for p in (c.get("prereqs") or []):
            if isinstance(p, dict) and p.get("id"):
                prereqs.append(str(p.get("id")))
            elif isinstance(p, str):
                prereqs.append(p.strip())
        prereqs = self._uniq_k([p for p in prereqs if p], k_prereqs)
        neighbors = []
        for n in (c.get("neighbors") or []):
            if isinstance(n, dict) and n.get("id"):
                neighbors.append(str(n.get("id")))
            elif isinstance(n, str):
                neighbors.append(n.strip())
        neighbors = self._uniq_k([n for n in neighbors if n], k_neighbors)
        title = str(c.get("name") or c.get("title") or concept_id)
        aliases = list(c.get("aliases") or self._infer_aliases(title))
        worked_examples = self._lookup_worked_examples(
            concept_id=concept_id,
            concept_title=title,
            concept_aliases=aliases,
            limit=3,
        )
        return KGContext(
            concept_id=concept_id,
            concept_title=title,
            concept_aliases=aliases,
            canonical_definition=definition,
            key_claims=key_claims[:5],
            evidence=evidence[:k_evidence],
            worked_examples=worked_examples,
            prereqs=prereqs,
            neighbors=neighbors,
            summary=str(c.get("summary") or "").strip(),
            domain=str(c.get("domain") or ""),
            domain_tags=list(c.get("domain_tags") or []),
        )

    def list_concepts(self, k: int = 50) -> List[str]:
        _ = self._load_tutor_ready()
        if self._schema == "simple" and self._simple_concepts:
            items = list(self._simple_concepts.items())
            # Prefer rank if present; otherwise fall back to importance_score; otherwise total_connections
            def _key(it):
                cid, c = it
                r = c.get("rank")
                r = int(r) if isinstance(r, (int, float)) else 10**9
                s = float(c.get("importance_score", 0.0) or 0.0)
                m = c.get("metrics") or {}
                tc = float(m.get("total_connections", 0.0) or 0.0)
                return (r, -s, -tc, str(cid))
            items.sort(key=_key)
            return [cid for cid, _c in items[:k]]
        tr = self._tutor_ready or {}
        # existing pipeline behavior (keep yours if you already have one)
        items = list(tr.items())
        items.sort(key=lambda it: (-float((it[1] or {}).get("total_connections", 0.0) or 0.0), str(it[0])))
        return [cid for cid, _info in items[:k]]

    def get_context(
        self,
        concept_id: str,
        bloom_target: BloomLevel,
        student_profile: StudentProfile,
        last_student_text: str,
        k_evidence: int = 3,
        k_prereqs: int = 2,
        k_neighbors: int = 3,
    ) -> KGContext:
        _ = self._load_tutor_ready()
        simple_ctx = self._get_simple_context(concept_id, k_evidence, k_prereqs, k_neighbors)
        if simple_ctx is not None:
            return simple_ctx
        if self._schema == "simple":
            return KGContext(
                concept_id=concept_id,
                concept_title=str(concept_id),
                canonical_definition="",
                key_claims=[],
                evidence=[],
                prereqs=[],
                neighbors=[],
                summary="",
            )
        tr = self._tutor_ready or {}
        concept_data = tr.get(concept_id)
        if not concept_data:
            # loose match by title/name
            for cid, info in tr.items():
                title = str(info.get("name") or info.get("title") or "").strip().lower()
                if title and title == concept_id.strip().lower():
                    concept_data = info
                    concept_id = cid
                    break

        edges = self._load_graph_edges()
        summary = self._read_text("ranked_summary.txt")
        definition, claims = self._parse_definition_and_claims(summary)
        evidence = self._load_chunks()

        if concept_data:
            definition = str(concept_data.get("canonical_definition") or definition or "")
            claims = [str(x).strip() for x in list(concept_data.get("key_claims") or claims) if str(x).strip()]
            claims = [x for x in claims if not self._is_low_evidence_claim(x)]
            canon_eqs = [str(x).strip() for x in list(concept_data.get("canonical_equations") or []) if str(x).strip()]
            for eq in canon_eqs[:4]:
                cl = f"Core equation: {eq}"
                if cl not in claims:
                    claims.append(cl)
            ev_list = concept_data.get("evidence") or []
            if ev_list:
                evidence = [
                    EvidenceSnippet(
                        text=str(e.get("text") if isinstance(e, dict) else e),
                        score=float(e.get("score", 0.0)) if isinstance(e, dict) else 0.0,
                        source=e.get("source") if isinstance(e, dict) else None,
                        tags=self._infer_evidence_tags(str(e.get("text") if isinstance(e, dict) else e)),
                        domain_tags=list(e.get("domain_tags") or []) if isinstance(e, dict) else [],
                        embedding=self._extract_embedding(e) if isinstance(e, dict) else None,
                    )
                    for e in ev_list
                ]
            prereqs_raw = concept_data.get("prereqs")
            if isinstance(prereqs_raw, list):
                prereqs = [str(p).strip() for p in prereqs_raw if str(p).strip()]
            else:
                prereqs = self._infer_prereqs(concept_id, edges, claims, k_prereqs)
            neighbors_raw = concept_data.get("neighbors")
            if isinstance(neighbors_raw, list):
                neighbors = [str(n).strip() for n in neighbors_raw if str(n).strip()]
            else:
                neighbors = self._infer_neighbors(concept_id, edges, k_neighbors)
            summary = str(concept_data.get("summary") or summary or "").strip()
            title = concept_data.get("name") or concept_data.get("title") or concept_id
            aliases = list(concept_data.get("aliases") or [])
            domain = str(concept_data.get("domain") or "")
            domain_tags = list(concept_data.get("domain_tags") or [])
            headings = concept_data.get("headings") or []
            if isinstance(headings, list):
                for h in headings:
                    if isinstance(h, str) and h.strip():
                        aliases.append(h.strip())
            for e in ev_list:
                if isinstance(e, dict) and e.get("heading"):
                    aliases.append(str(e.get("heading")).strip())
        else:
            prereqs = self._infer_prereqs(concept_id, edges, claims, k_prereqs)
            neighbors = self._infer_neighbors(concept_id, edges, k_neighbors)
            title = concept_id
            aliases = self._infer_aliases(title)
            domain = ""
            domain_tags = []
        worked_examples = self._lookup_worked_examples(
            concept_id=concept_id,
            concept_title=title,
            concept_aliases=aliases,
            limit=3,
        )

        return KGContext(
            concept_id=concept_id,
            concept_title=title,
            concept_aliases=aliases or self._infer_aliases(title),
            canonical_definition=definition,
            key_claims=claims[:5],
            evidence=evidence[:k_evidence],
            worked_examples=worked_examples,
            prereqs=prereqs,
            neighbors=neighbors,
            summary=summary.strip(),
            domain=domain,
            domain_tags=domain_tags,
        )
