"""Shared helpers for direct ESMFold2 VHH CDR design and crystal-docked polish.

Environment variables are set before JAX is imported. Mosaic loads weights from
``MOSAIC_CACHE_DIR/huggingface`` (not ``HF_HOME``); both are pointed at the
project cache so ``biohub/ESMFold2*`` and ``biohub/ESMC-6B`` resolve locally.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
os.environ.setdefault("MOSAIC_CACHE_DIR", str(ROOT / "cache" / "mosaic"))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "cache" / "mosaic" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if "ESMCFOLD_CCD_PATH" not in os.environ:
    _ccd_hits = sorted(
        (ROOT / "cache" / "mosaic" / "huggingface" / "models--biohub--ESMFold2" / "snapshots").glob("*/ccd.pkl")
    )
    if _ccd_hits:
        os.environ["ESMCFOLD_CCD_PATH"] = str(_ccd_hits[0])
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")

import gc
import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import mosaic.losses.structure_prediction as sp
from mosaic.common import TOKENS, LossTerm
from mosaic.losses.esmc import ESMCPseudoPerplexity, load_esmc
from mosaic.losses.esmfold2 import StackedEsmFold2, StackedEsmFold2PLL
from mosaic.losses.transformations import SetPositions
from mosaic.models.esmfold2 import (
    ESMFold2,
    ESMFold2ExperimentalFast,
    ESMFold2ExperimentalFast2025,
)
from mosaic.optimizers import batched_simplex_APGM
from mosaic.structure_prediction import TargetChain

C_IDX = TOKENS.index("C")
TOKENS_19 = TOKENS[:C_IDX] + TOKENS[C_IDX + 1 :]
DIPEPTIDES = ("NG", "NS", "DG", "DS")

# Experimental-Fast confidence heads are real (unlike the base* sweep, whose
# pLDDT/PAE are zeros). sample_structure already evaluates them inside every
# build_loss call, so these interface terms do not add a trunk pass.
# Distogram bins on the experimental checkpoints run 2–52 Å, so a 20 Å
# contact cutoff sits inside the histogram.
PAE_WEIGHT = 0.05
IPTM_WEIGHT = 0.04


class BanCdrCysteine(LossTerm):
    """Optimize a 19-letter simplex with the Cys column hard-zeroed.

    ``SetPositions`` still sees a 20-way distribution, but the Cys slot is the
    constant 0 inserted here, so CDR gradients cannot put mass on Cys.
    Framework cysteines are not in this simplex; they stay fixed.
    """

    inner: LossTerm
    c_index: int = eqx.field(static=True)

    def __call__(self, seq19, *, key):
        seq20 = jnp.insert(seq19, self.c_index, 0.0, axis=-1)
        return self.inner(seq20, key=key)


def chem_liability_count(seq: str) -> int:
    """NG + NS + DG + DS + non-overlapping-style NxS/T count (x != P)."""
    s = seq.strip().upper()
    n_nx = sum(
        1
        for i in range(len(s) - 2)
        if s[i] == "N" and s[i + 1] != "P" and s[i + 2] in "ST"
    )
    return s.count("NG") + s.count("DG") + s.count("DS") + s.count("NS") + n_nx


def liability_hits(seq: str, mutable: set[int]) -> list[tuple[int, ...]]:
    """Motifs that touch a designable position, including CDR/framework junctions."""
    hits: list[tuple[int, ...]] = []
    for i in range(len(seq) - 1):
        if seq[i : i + 2] in DIPEPTIDES and (i in mutable or i + 1 in mutable):
            hits.append((i, i + 1))
    for i in range(len(seq) - 2):
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST":
            window = (i, i + 1, i + 2)
            if any(p in mutable for p in window):
                hits.append(window)
    return hits


def _entropy(row: np.ndarray) -> float:
    p = np.clip(row.astype(np.float64), 0.0, None)
    p = p / max(p.sum(), 1e-12)
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum())


def expand_pssm19(pssm19: np.ndarray) -> np.ndarray:
    """Insert a zero Cys column so axis -1 is mosaic ``TOKENS`` order."""
    pssm19 = np.asarray(pssm19, dtype=np.float64)
    zeros = np.zeros(pssm19.shape[:-1] + (1,), dtype=np.float64)
    return np.concatenate([pssm19[..., :C_IDX], zeros, pssm19[..., C_IDX:]], axis=-1)


def decode_cdr(template: str, design_positions: np.ndarray, tokens: np.ndarray) -> str:
    chars = list(template)
    for pos, tok in zip(design_positions, tokens):
        aa = TOKENS[int(tok)]
        if aa == "C":
            raise RuntimeError(f"Cys decoded at CDR position {int(pos)}")
        chars[int(pos)] = aa
    return "".join(chars)


def argmax_skip_cys(pssm20: np.ndarray) -> np.ndarray:
    masked = np.array(pssm20, dtype=np.float64, copy=True)
    masked[..., C_IDX] = -1.0
    return masked.argmax(axis=-1)


def scrub_liabilities(
    seq: str,
    pssm20: np.ndarray,
    design_positions: np.ndarray,
    *,
    max_passes: int = 64,
) -> tuple[str, int]:
    """Replace the highest-entropy residue in each CDR-overlapping liability.

    Candidates are tried in PSSM order, starting at the 2nd-best amino acid
    (the argmax is the residue already written). Cys is never chosen. A
    substitution is kept only when the global liability count strictly falls,
    so the edit cannot trade one motif for another. If the PSSM ranking is
    stuck, the remaining non-Cys amino acids are tried, then pairs inside
    that motif.
    """
    mutable = [int(p) for p in design_positions]
    mut_set = set(mutable)
    row_of = {p: i for i, p in enumerate(mutable)}
    chars = list(seq)
    edits = 0
    stalled: set[int] = set()

    def _apply(pos: int, aa: str) -> bool:
        nonlocal chars, edits
        if aa == "C" or aa == chars[pos]:
            return False
        trial = chars.copy()
        trial[pos] = aa
        if chem_liability_count("".join(trial)) < chem_liability_count("".join(chars)):
            chars = trial
            edits += 1
            return True
        return False

    def _ranked_aas(pos: int) -> list[str]:
        order = np.argsort(-pssm20[row_of[pos]])
        ranked = [TOKENS[int(i)] for i in order if TOKENS[int(i)] != "C"]
        # Drop the current identity so the first try is the 2nd-best when
        # the decoded residue is still the PSSM mode.
        if ranked and ranked[0] == chars[pos]:
            ranked = ranked[1:]
        else:
            ranked = [aa for aa in ranked if aa != chars[pos]]
        for aa in TOKENS:
            if aa != "C" and aa != chars[pos] and aa not in ranked:
                ranked.append(aa)
        return ranked

    for _ in range(max_passes):
        if chem_liability_count("".join(chars)) == 0:
            break
        hits = liability_hits("".join(chars), mut_set)
        if not hits:
            break
        positions = [p for hit in hits for p in hit if p in mut_set and p not in stalled]
        if not positions:
            # Pair fallback inside the first remaining hit.
            hit = next(h for h in hits if any(p in mut_set for p in h))
            sites = [p for p in hit if p in mut_set]
            fixed = False
            if len(sites) >= 2:
                base = chem_liability_count("".join(chars))
                for a in _ranked_aas(sites[0]):
                    for b in _ranked_aas(sites[1]):
                        trial = chars.copy()
                        trial[sites[0]] = a
                        trial[sites[1]] = b
                        if chem_liability_count("".join(trial)) < base:
                            chars = trial
                            edits += 2
                            fixed = True
                            break
                    if fixed:
                        break
            if not fixed:
                break
            continue
        pos = max(positions, key=lambda q: _entropy(pssm20[row_of[q]]))
        if not any(_apply(pos, aa) for aa in _ranked_aas(pos)):
            stalled.add(pos)
    return "".join(chars), edits


def build_template(framework: dict, cdr3_len: int | None = None) -> tuple[str, np.ndarray]:
    c3 = framework["cdr3_len"] if cdr3_len is None else int(cdr3_len)
    if c3 < 1:
        raise ValueError(f"cdr3_len must be positive, got {c3}")
    parts = [
        framework["fr1"],
        "X" * int(framework["cdr1_len"]),
        framework["fr2"],
        "X" * int(framework["cdr2_len"]),
        framework["fr3"],
        "X" * c3,
        framework["fr4"],
    ]
    template = "".join(parts)
    design = np.asarray([i for i, aa in enumerate(template) if aa == "X"], dtype=np.int32)
    if cdr3_len is None:
        if template != framework["masked_sequence"]:
            raise ValueError(f"{framework['name']} template does not match masked_sequence")
        if design.tolist() != list(framework["cdr_indices"]):
            raise ValueError(f"{framework['name']} CDR indices drifted")
        if len(template) != int(framework["length"]):
            raise ValueError(f"{framework['name']} length mismatch")
    n_framework_cys = sum(template[i] == "C" for i in range(len(template)) if template[i] != "X")
    if n_framework_cys != 2:
        raise ValueError(f"{framework['name']} has {n_framework_cys} framework cysteines, expected 2")
    return template, design


def load_target_spec(path: Path) -> dict:
    import json

    spec = json.loads(Path(path).read_text())
    chains = spec["chains"]
    if not chains:
        raise ValueError("target spec has no chains")
    for ch in chains:
        seq = ch["sequence"].strip().upper()
        bad = [aa for aa in seq if aa not in TOKENS]
        if bad:
            raise ValueError(f"chain {ch.get('chain_id')} has nonstandard residues")
        ch["sequence"] = seq
    if "epitopes" not in spec:
        raise ValueError("target spec needs an epitopes map")
    return spec


def epitope_indices(spec: dict, epitope_tag: str) -> np.ndarray:
    """0-based indices into the concatenated target block.

    ``BinderTargetContact`` slices ``distogram[:binder, binder:]`` and then
    indexes that target block with ``epitope_idx``. Adding ``len(VHH)`` here
    would select the wrong target column (and can still be in-range, so it
    fails silently). Chain order is the order of ``spec['chains']``.
    """
    groups = spec["epitopes"]
    if epitope_tag not in groups:
        known = ", ".join(sorted(groups))
        raise ValueError(f"epitope tag {epitope_tag!r} not in spec ({known})")
    hotspots = groups[epitope_tag]
    indices: list[int] = []
    offset = 0
    chain_ids = []
    for ch in spec["chains"]:
        cid = str(ch["chain_id"])
        chain_ids.append(cid)
        seq_len = len(ch["sequence"])
        for res1 in hotspots.get(cid, []):
            res1 = int(res1)
            if not 1 <= res1 <= seq_len:
                raise ValueError(f"{epitope_tag} chain {cid} hotspot {res1} outside 1..{seq_len}")
            indices.append(offset + res1 - 1)
        offset += seq_len
    missing = sorted(set(hotspots) - set(chain_ids))
    if missing:
        raise ValueError(f"{epitope_tag} names unknown chains {missing}")
    if not indices:
        raise ValueError(f"{epitope_tag} has no hotspot residues")
    epi = np.asarray(indices, dtype=np.int32)
    if int(epi.min()) < 0 or int(epi.max()) >= offset:
        raise ValueError("epitope index fell outside the concatenated target")
    return epi


def target_chains(spec: dict, *, use_msa: bool = False) -> list[TargetChain]:
    return [TargetChain(ch["sequence"], use_msa=use_msa) for ch in spec["chains"]]


def structure_loss(paratope_idx: np.ndarray, epitope_idx: np.ndarray) -> LossTerm:
    return (
        0.5 * sp.WithinBinderContact(num_contacts_per_residue=2)
        + 0.8
        * sp.BinderTargetContact(
            paratope_idx=np.asarray(paratope_idx, dtype=np.int32),
            epitope_idx=np.asarray(epitope_idx, dtype=np.int32),
            contact_distance=20.0,
        )
        + 0.2 * sp.DistogramRadiusOfGyration()
        + PAE_WEIGHT * sp.BinderTargetPAE()
        + IPTM_WEIGHT * sp.IPTMLoss()
    )


def strip_esmc(model):
    return eqx.tree_at(lambda m: m.esmc, model, None)


def add_esmc(model, esmc):
    return eqx.tree_at(lambda m: m.esmc, model, esmc, is_leaf=lambda x: x is None)


def load_folded_pair(*, use_full: bool = False):
    """Offline CPU-staged bf16 loader for Experimental-Fast-2025 (or Full ESMFold2) + ESMC-6B.

    Converts PyTorch weights to Equinox on CPU in bfloat16 before placing them
    on GPU so peak VRAM remains ~17 GB with zero network access.
    """
    import esmjfold2
    import torch
    from esm.models.esmfold2 import EsmFold2ExperimentalModel, EsmFold2Model
    from mosaic.cache import cache_dir
    from mosaic.models.esmc import esmc_bfloat16
    from mosaic.models.esmfold2 import (
        _probe_alphabets,
        _staticize_scalar_config,
        distogram_bin_centers,
    )

    hf = cache_dir() / "huggingface"
    full_tm = EsmFold2Model.from_pretrained(
        "biohub/ESMFold2",
        cache_dir=hf,
        device="cpu",
        load_esmc=True,
        dtype=torch.float32,
        esmc_precision="fp32",
        local_files_only=True,
    ).eval()
    esmc_torch = full_tm.esmc
    if use_full:
        full_tm.esmc = None
        trunk_tm = full_tm
        max_dist = 22.0
    else:
        del full_tm
        gc.collect()
        trunk_tm = EsmFold2ExperimentalModel.from_pretrained(
            "biohub/ESMFold2-Experimental-Fast-Cutoff2025",
            cache_dir=hf,
            device="cpu",
            load_esmc=False,
            dtype=torch.float32,
            local_files_only=True,
        ).eval()
        max_dist = 52.0

    gpu_dev = jax.devices("gpu")[0]
    cpu_dev = jax.devices("cpu")[0]
    with jax.default_device(cpu_dev):
        eqx_esmc = esmc_bfloat16(_staticize_scalar_config(esmjfold2.from_torch(esmc_torch)))
        del esmc_torch
        gc.collect()
        eqx_exp = _staticize_scalar_config(esmjfold2.from_torch(trunk_tm))
        del trunk_tm
        gc.collect()

    eqx_esmc = jax.tree.map(lambda x: jax.device_put(x, gpu_dev) if hasattr(x, "shape") else x, eqx_esmc)
    eqx_exp = jax.tree.map(lambda x: jax.device_put(x, gpu_dev) if hasattr(x, "shape") else x, eqx_exp)
    perm, unk, e2a = _probe_alphabets()
    n_bins = int(eqx_exp.distogram_head.weight.shape[0])
    primary = ESMFold2(
        esmf=eqx_exp,
        esmc=None,
        res_type_perm=jnp.asarray(perm),
        distogram_bins=distogram_bin_centers(n_bins, 2.0, max_dist),
        esmc_token_of_aa=jnp.asarray(e2a),
        unk_input_id=unk,
    )
    return primary, None, eqx_esmc


class _EsmcBox(eqx.Module):
    esmc: object


def make_design_loss(primary, secondary, esmc, template: str, design_positions, epitope_idx, pack, recycling_steps: int):
    loss_term = structure_loss(design_positions, epitope_idx)

    def _build(model):
        folded = dataclasses.replace(model, lm_dropout=0.5)
        return folded.build_loss(loss=loss_term, features=pack, recycling_steps=recycling_steps)

    losses = [_build(primary)] + ([_build(secondary)] if secondary is not None else [])
    if hasattr(esmc, "lm_head") and esmc.lm_head is not None:
        stacked = StackedEsmFold2PLL(
            structure_losses=losses,
            esmc=esmc,
            pll=ESMCPseudoPerplexity(esm=None, design_idx=jnp.asarray(design_positions)),
            pll_weight=0.5,
        )
    else:
        stacked = StackedEsmFold2(structure_losses=losses, esmc=_EsmcBox(esmc=esmc))
    return BanCdrCysteine(SetPositions.from_sequence(template, stacked), c_index=C_IDX)


def run_apgm(loss, *, batch_size: int, n_pos: int, n_soft: int, n_sharp: int, seed: int, init):
    _, pssm = batched_simplex_APGM(
        loss_function=loss,
        x=init,
        n_steps=n_soft,
        stepsize=0.10 * float(np.sqrt(n_pos)),
        momentum=0.5,
        scale=1.0,
        max_gradient_norm=1.0,
        key=jax.random.key(seed + 1),
    )
    pssm_sharp, _ = batched_simplex_APGM(
        loss_function=loss,
        x=jnp.log(pssm + 1e-5),
        n_steps=n_sharp,
        stepsize=0.05 * float(np.sqrt(n_pos)),
        momentum=0.0,
        scale=1.3,
        logspace=True,
        max_gradient_norm=1.0,
        key=jax.random.key(seed + 2),
    )
    return np.asarray(pssm_sharp)


def gumbel_init(batch_size: int, n_pos: int, seed: int, scale: float = 0.75):
    logits = scale * jax.random.gumbel(jax.random.key(seed), shape=(batch_size, n_pos, 19))
    return jax.nn.softmax(logits, axis=-1)


def wt_biased_init(seq: str, positions: np.ndarray, batch_size: int, seed: int, wt_logit: float = 4.0, gumbel: float = 0.35):
    rows = []
    for pos in positions:
        aa = seq[int(pos)]
        if aa == "C":
            raise ValueError(f"design position {int(pos)} is cysteine; refusing to polish the disulfide")
        logits = np.zeros(19, dtype=np.float32)
        if aa != "X":
            logits[TOKENS_19.index(aa)] = wt_logit
        rows.append(logits)
    base = jnp.asarray(np.stack(rows))
    out = []
    for b in range(batch_size):
        noise = gumbel * jax.random.gumbel(jax.random.key(seed + 17 * b), shape=base.shape)
        out.append(jax.nn.softmax(base + noise, axis=-1))
    return jnp.stack(out, axis=0)


def sequences_from_pssm(template: str, design_positions: np.ndarray, pssm19: np.ndarray) -> list[tuple[str, int]]:
    pssm20 = expand_pssm19(pssm19)
    out = []
    for row20 in pssm20:
        tokens = argmax_skip_cys(row20)
        raw = decode_cdr(template, design_positions, tokens)
        cleaned, edits = scrub_liabilities(raw, row20, design_positions)
        if cleaned.count("C") != 2:
            raise RuntimeError(f"n_cys={cleaned.count('C')} after Cys-banned decode")
        out.append((cleaned, edits))
    return out


def score_binder(model, esmc, pack, seq: str, *, recycling_steps: int, sampler_steps: int, key):
    """Design-time iPTM on the refresh ``binder_features`` pack.

    Geometry and ESMC features are rebuilt from argmax(PSSM) inside predict,
    which is the single-pass design score. A separate ``target_only_features``
    repredict is the stricter judge and is selected with ``native_pack=True``
    via :func:`score_native`.
    """
    ids = jnp.asarray([TOKENS.index(aa) for aa in seq])
    pred = add_esmc(model, esmc).predict(
        PSSM=jax.nn.one_hot(ids, 20),
        features=pack,
        recycling_steps=recycling_steps,
        sampler=model.sampler(sampler_steps),
        key=key,
    )
    plddt = np.asarray(pred.plddt, dtype=np.float64).reshape(-1)[: len(seq)]
    if plddt.size and float(plddt.max()) <= 1.5:
        plddt = plddt * 100.0
    return float(pred.iptm), float(plddt.mean())


def score_native(model, esmc, spec: dict, seq: str, *, recycling_steps: int, sampler_steps: int, key):
    """One ``target_only_features`` pass of the designed complex (real side chains)."""
    chains = [TargetChain(seq, use_msa=False), *target_chains(spec)]
    folded = add_esmc(model, esmc)
    pack, writer = folded.target_only_features(chains)
    # iPTM uses PSSM.shape[0] as the binder length. Passing the one-hot keeps
    # that length correct; a native pack has no geometry refresh, so this only
    # rewrites res_type to the same sequence already baked into the features.
    ids = jnp.asarray([TOKENS.index(aa) for aa in seq])
    pred = folded.predict(
        PSSM=jax.nn.one_hot(ids, 20),
        features=pack,
        writer=writer,
        recycling_steps=recycling_steps,
        sampler=model.sampler(sampler_steps),
        key=key,
    )
    plddt = np.asarray(pred.plddt, dtype=np.float64).reshape(-1)[: len(seq)]
    if plddt.size and float(plddt.max()) <= 1.5:
        plddt = plddt * 100.0
    return float(pred.iptm), float(plddt.mean())


def contiguous_blocks(indices: list[int]) -> list[tuple[int, int]]:
    if not indices:
        return []
    ordered = sorted(indices)
    blocks = []
    start = prev = ordered[0]
    for idx in ordered[1:]:
        if idx == prev + 1:
            prev = idx
            continue
        blocks.append((start, prev))
        start = prev = idx
    blocks.append((start, prev))
    return blocks


def vernier_positions(seq: str, cdr_positions: list[int], flank: int) -> list[int]:
    """Framework residues flanking each CDR block, never a cysteine."""
    cdr = set(cdr_positions)
    picked = []
    for start, end in contiguous_blocks(cdr_positions):
        for pos in range(start - flank, start):
            if 0 <= pos < len(seq) and pos not in cdr and seq[pos] != "C":
                picked.append(pos)
        for pos in range(end + 1, end + 1 + flank):
            if 0 <= pos < len(seq) and pos not in cdr and seq[pos] != "C":
                picked.append(pos)
    return sorted(set(picked))


def locate_cdrs_by_framework(seq: str, frameworks: list[dict]) -> tuple[str, list[int]]:
    for fw in frameworks:
        fr1, fr2, fr3, fr4 = fw["fr1"], fw["fr2"], fw["fr3"], fw["fr4"]
        if not seq.startswith(fr1):
            continue
        i2 = seq.find(fr2, len(fr1))
        if i2 < 0:
            continue
        i3 = seq.find(fr3, i2 + len(fr2))
        if i3 < 0:
            continue
        i4 = seq.find(fr4, i3 + len(fr3))
        if i4 < 0 or i4 + len(fr4) != len(seq):
            continue
        cdr = (
            list(range(len(fr1), i2))
            + list(range(i2 + len(fr2), i3))
            + list(range(i3 + len(fr3), i4))
        )
        return fw["name"], cdr
    raise ValueError("template frameworks did not match any entry; pass --cdr-indices")


def parse_cdr_indices(spec: str, length: int) -> list[int]:
    """Comma-separated 1-based inclusive ranges (``25-33,51-58``) or single residues."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a), int(b)
            if start > end:
                raise ValueError(f"CDR range {part} is reversed")
            out.extend(range(start - 1, end))
        else:
            out.append(int(part) - 1)
    if any(i < 0 or i >= length for i in out):
        raise ValueError("CDR index outside the template")
    return sorted(set(out))


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items = []
    name = None
    buf: list[str] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                items.append((name, "".join(buf).upper()))
            name = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if name is not None:
        items.append((name, "".join(buf).upper()))
    return items


def max_known_identity(seq: str, known: list[tuple[str, str]]) -> float:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from check_novelty import global_alignment_stats

    best = 0.0
    for _, other in known:
        ident, cov = global_alignment_stats(seq, other)
        if cov >= 0.80 and ident > best:
            best = ident
    return round(100.0 * best, 2)


def run_cpu_self_tests() -> None:
    """Indexing and liability checks that do not load weights."""
    import json

    spec = json.loads((ROOT / "other_tracks/track02_tnfa/data/tnfa_target_spec.json").read_text())
    epi = epitope_indices(spec, "tnfr_cleft")
    # Chain A residue 20 -> target index 19. Adding a 124 aa binder would
    # land on target index 143, which is in-range for a 471 aa trimer and
    # would silently contact the wrong residue.
    assert 19 in epi.tolist()
    assert 143 not in epi.tolist()
    assert int(epi.max()) < 3 * 157
    rim = epitope_indices(spec, "ada_vhh3_rim")
    assert 157 + 104 - 1 in rim.tolist()
    frameworks = json.loads((ROOT / "other_tracks/track02_tnfa/data/vhh_frameworks.json").read_text())
    template, design = build_template(frameworks[0])
    assert len(template) == 124 and template.count("C") == 2
    # Plant NG inside CDR1 and confirm the 2nd-best amino acid clears it.
    chars = ["A" if aa == "X" else aa for aa in template]
    chars[25] = "N"
    chars[26] = "G"
    dirty = "".join(chars)
    assert chem_liability_count(dirty) >= 1
    pssm = np.full((design.size, 20), 0.01, dtype=np.float64)
    for i, pos in enumerate(design):
        pssm[i, TOKENS.index(chars[int(pos)])] = 0.80
        if chars[int(pos)] != "A":
            pssm[i, TOKENS.index("A")] = 0.15
    pssm[:, C_IDX] = 0.0
    cleaned, edits = scrub_liabilities(dirty, pssm, design)
    assert edits >= 1
    assert chem_liability_count(cleaned) == 0
    assert cleaned.count("C") == 2
    assert "C" not in "".join(cleaned[i] for i in design)
    print(f"cpu self-test ok  tnfr_hotspots={len(epi)} rim_hotspots={len(rim)} scrub_edits={edits}")


if __name__ == "__main__":
    run_cpu_self_tests()
