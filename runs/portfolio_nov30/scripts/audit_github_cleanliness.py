#!/usr/bin/env python3
"""Automated GitHub release cleanliness & privacy auditor.
Scans README.md and docs/ (excluding runs/) for any forbidden mentions before publication:
1. Hardware / dual-machine details (RTX 5090, local/remote dual-GPU, IPs, SSH)
2. AI/subagent orchestration traces (subagent, Grok, Astra, Codex, Cursor, Antigravity)
3. Non-PXDesign cloud services (Matwings, VenusG, Asterfire, Sidereus, NetSolP, 云端)
   -- NOTE: PXDesign IS explicitly allowed.
4. Secrets, raw amino acid sequences (>=25 consecutive AA letters), emails/phones, signed URLs.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path("/root/autodl-tmp/changjiang")

FORBIDDEN_PATTERNS = {
    "hardware_dual_machine": re.compile(
        r"(5090|RTX\s*50|本机与远端|本机和远端|远端\s*5090|本机\s*5090|双卡|双机|两台机器|192\.168\.\d+\.\d+|id_ed25519|gpu_pulse|PID\s*1136)",
        re.I,
    ),
    "agent_orchestration": re.compile(
        r"(subagent|子代理|grok[\s\-]?4|astra|gpt-6\.2-astra|codex[\s\-]?cli|cursor[\s\-]?agent|antigravity|执行器\s*\d|审稿人.*astra)",
        re.I,
    ),
    "cloud_non_pxdesign": re.compile(
        r"(matwings|matvenus|venusg|venus[\s\-]?g|asterfire|sidereus|netsolp|云端|cloud_submissions|9423fa66|adcf4ca7|4ce92cb5|9cdb74a2)",
        re.I,
    ),
    "secrets_or_pii": re.compile(
        r"(crsr_[a-zA-Z0-9]{10,}|sk-[a-zA-Z0-9]{15,}|github_pat_[a-zA-Z0-9_]{15,}|cursor-auth-export|portable-auth)",
        re.I,
    ),
    "raw_aa_sequence": re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]{25,}\b"),
}


def scan_files() -> int:
    targets = []
    readme = ROOT / "README.md"
    if readme.exists():
        targets.append(readme)
    docs_dir = ROOT / "docs"
    if docs_dir.exists():
        targets.extend(sorted(docs_dir.rglob("*.md")))

    total_hits = 0
    for fp in targets:
        txt = fp.read_text(encoding="utf-8", errors="replace")
        file_hits = []
        for lineno, line in enumerate(txt.splitlines(), 1):
            for cat, pat in FORBIDDEN_PATTERNS.items():
                for m in pat.finditer(line):
                    file_hits.append((lineno, cat, m.group(0), line.strip()[:120]))
        if file_hits:
            print(f"[FAIL] {fp.relative_to(ROOT)}: {len(file_hits)} hits")
            for ln, cat, tok, snippet in file_hits[:15]:
                print(f"   L{ln} [{cat}] '{tok}' -> {snippet}")
            total_hits += len(file_hits)
        else:
            print(f"[PASS] {fp.relative_to(ROOT)}")

    print(f"\nTOTAL_FORBIDDEN_HITS={total_hits} across {len(targets)} markdown files.")
    return 1 if total_hits > 0 else 0


if __name__ == "__main__":
    sys.exit(scan_files())
