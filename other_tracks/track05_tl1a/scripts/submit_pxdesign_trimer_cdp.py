#!/usr/bin/env python3
"""Submit eight TL1A Extended-Mode PXDesign jobs on px1..px4.

The live form rejects a full 2RE9 trimer crop. Probed on px4 with chains
A0/B1/C2, 164 residues each: "The target length must be in the range
[50,450]. Current length: 492." These jobs therefore upload the A/B dimer
and keep the requested hotspot sets (7, 8, 10, and 8 sites; never above 10).

Does not connect to port 9225. Does not print emails, tokens, or sequences.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_pxdesign_cdp as base

DIMER = Path(
    "/root/autodl-tmp/changjiang/other_tracks/track05_tl1a/data/pdbs/"
    "tl1a_2re9_dimerAB_clean.pdb"
)
OUT = base.OUT
TRIMER_CROP_ERROR = (
    "The target length must be in the range [50,450]. Current length: 492."
)

base.PDB = DIMER
base.AUTHOR_AA.update({103: "R", 187: "S", 188: "Y", 190: "E"})

# UI display numbers when the viewer origin is 1 (author - 87).
# Checked on every upload before the hotspot OK button, including sites
# that are not themselves hotspots on that job.
SENTINELS = {
    "A": {16: "R", 120: "N"},
    "B": {100: "S", 101: "Y", 103: "E"},
}

JOBS = [
    {
        "account": "px1",
        "port": 9221,
        "job_name": "tl1a_tri_px1_floor_L80",
        "binder_length": 80,
        "panel": "trimer_cleft_floor",
        "author_hotspots": {"A": [207, 208, 209, 241], "B": [175, 176, 192]},
        "screenshot": "tri_px1_floor_L80.png",
    },
    {
        "account": "px1",
        "port": 9221,
        "job_name": "tl1a_tri_px1_floor_L92",
        "binder_length": 92,
        "panel": "trimer_cleft_floor",
        "author_hotspots": {"A": [207, 208, 209, 241], "B": [175, 176, 192]},
        "screenshot": "tri_px1_floor_L92.png",
    },
    {
        "account": "px2",
        "port": 9222,
        "job_name": "tl1a_tri_px2_dr3de_L76",
        "binder_length": 76,
        "panel": "trimer_dr3_de_loop",
        "author_hotspots": {"A": [207, 208, 209, 241], "B": [187, 188, 190, 192]},
        "screenshot": "tri_px2_dr3de_L76.png",
    },
    {
        "account": "px2",
        "port": 9222,
        "job_name": "tl1a_tri_px2_dr3de_L90",
        "binder_length": 90,
        "panel": "trimer_dr3_de_loop",
        "author_hotspots": {"A": [207, 208, 209, 241], "B": [187, 188, 190, 192]},
        "screenshot": "tri_px2_dr3de_L90.png",
    },
    {
        "account": "px3",
        "port": 9223,
        "job_name": "tl1a_tri_px3_rim10_L74",
        "binder_length": 74,
        "panel": "trimer_cleft_rim",
        "author_hotspots": {
            "A": [156, 158, 207, 208, 209, 239, 241],
            "B": [175, 176, 192],
        },
        "screenshot": "tri_px3_rim10_L74.png",
    },
    {
        "account": "px3",
        "port": 9223,
        "job_name": "tl1a_tri_px3_rim10_L86",
        "binder_length": 86,
        "panel": "trimer_cleft_rim",
        "author_hotspots": {
            "A": [156, 158, 207, 208, 209, 239, 241],
            "B": [175, 176, 192],
        },
        "screenshot": "tri_px3_rim10_L86.png",
    },
    {
        "account": "px4",
        "port": 9224,
        "job_name": "tl1a_tri_px4_c03v_L78",
        "binder_length": 78,
        "panel": "trimer_c03v_dr3_selective",
        "author_hotspots": {"A": [103, 156, 157, 158, 207, 208, 239, 241]},
        "screenshot": "tri_px4_c03v_L78.png",
    },
    {
        "account": "px4",
        "port": 9224,
        "job_name": "tl1a_tri_px4_c03v_L94",
        "binder_length": 94,
        "panel": "trimer_c03v_dr3_selective",
        "author_hotspots": {"A": [103, 156, 157, 158, 207, 208, 239, 241]},
        "screenshot": "tri_px4_c03v_L94.png",
    },
]


def click_seq(page, chain: str, seqid: int, modifiers=None) -> None:
    """Scroll the sequence pane, then click. Avoids the fixed sidebar."""
    hit = page.evaluate(
        """([chain, seqid]) => {
          const label = [...document.querySelectorAll('.msp-sequence-chain-label')]
            .find((el) => el.textContent.trim() === chain);
          if (!label) return {ok: false, reason: 'missing chain'};
          const span = label.nextElementSibling.querySelector(`[data-seqid="${seqid}"]`);
          if (!span) return {ok: false, reason: 'missing seqid'};
          const scroller = span.closest('.msp-sequence-wrapper-non-empty');
          if (scroller) {
            const box = scroller.getBoundingClientRect();
            const pre = span.getBoundingClientRect();
            scroller.scrollTop += (pre.top - box.top) - 36;
          }
          const rect = span.getBoundingClientRect();
          window.scrollBy(rect.x - 430, rect.y - 180);
          const moved = span.getBoundingClientRect();
          const x = moved.x + moved.width / 2;
          const y = moved.y + moved.height / 2;
          const target = document.elementFromPoint(x, y);
          return {
            ok: target === span && x >= 260 && y >= 40 && y <= window.innerHeight - 20,
            x, y,
            hit: target ? String(target.className || target.tagName).slice(0, 80) : ''
          };
        }""",
        [chain, seqid],
    )
    if not hit.get("ok"):
        raise RuntimeError(f"click target for {chain}:{seqid} is {hit.get('hit') or hit}")
    keys = list(modifiers or [])
    for key in keys:
        page.keyboard.down(key)
    try:
        page.mouse.click(hit["x"], hit["y"])
    finally:
        for key in reversed(keys):
            page.keyboard.up(key)


def upload_dimer(page) -> None:
    """Reload Extended Mode, then upload the A/B dimer.

    A leftover trimer viewer still has three chains. Reloading drops it so the
    file input cannot be mistaken for an already-loaded structure.
    """
    page.goto(
        "https://protenix-server.com/model/design/add/extended",
        wait_until="domcontentloaded",
    )
    page.wait_for_timeout(800)
    base.dismiss_overlays(page)
    base.ensure_file_mode(page)
    page.locator("input[type=file]").set_input_files(str(DIMER))
    page.wait_for_function(
        """() => {
          const labels = [...document.querySelectorAll('.msp-sequence-chain-label')]
            .map((el) => el.textContent.trim());
          return labels.length === 2
            && labels[0] === 'A0'
            && labels[1] === 'B1'
            && !document.querySelector('.msp-no-webgl');
        }""",
        timeout=45000,
    )
    page.wait_for_timeout(500)


def annotate(record: dict, job: dict) -> dict:
    record["length_window"] = str(job["binder_length"])
    record["panel"] = job["panel"]
    record["target_pdb"] = DIMER.name
    record["target_chains"] = ["A", "B"]
    record["trimer_attempt"] = {
        "pdb": "tl1a_2re9_trimer_clean.pdb",
        "ui_chains": ["A0", "B1", "C2"],
        "crop": "A0:1-164,B1:1-164,C2:1-164",
        "status": "rejected",
        "error": TRIMER_CROP_ERROR,
        "screenshot": "trimer_crop_after_ok_px4.png",
    }
    record["fallback"] = "dimerAB_because_trimer_crop_492_exceeds_450"
    n_hot = sum(len(v) for v in job["author_hotspots"].values())
    record["n_hotspots"] = n_hot
    if n_hot > 10:
        raise RuntimeError(f"{job['job_name']} has {n_hot} hotspots")
    return record


def submit_one(page, job: dict, numbering: dict) -> dict:
    record = annotate(
        {
            "account": job["account"],
            "port": job["port"],
            "job_name": job["job_name"],
            "design_history_url": base.HISTORY_URL,
            "status": "not_submitted",
            "binder_length": job["binder_length"],
            "mode": "extended",
        },
        job,
    )
    existing = base.find_job(page, job["job_name"])
    if existing:
        raw = base.job_status_of(existing)
        record["status"] = base.normalize_status(raw)
        record["status_raw"] = raw
        task_id = base.job_id_of(existing)
        if task_id:
            record["task_id"] = task_id
        record["design_history_url"] = base.screenshot_history(page, job["screenshot"])
        print(f"{job['account']} already has {job['job_name']} status={record['status']}", flush=True)
        return record

    base.open_extended(page)
    if not base.webgl_ok(page):
        raise RuntimeError("WebGL context is missing; hotspot selection cannot run")
    base.reset_form(page)
    upload_dimer(page)
    labels = base.chain_labels(page)
    print(f"{job['account']} chain labels: {labels}", flush=True)
    if labels != ["A0", "B1"]:
        raise RuntimeError(f"dimer upload must show only A0 and B1, saw {labels}")

    chain_a = base.UI_CHAIN["A"]
    chain_b = base.UI_CHAIN["B"]
    first = base.first_display_number(page, chain_a)
    first_b = base.first_display_number(page, chain_b)
    if first != first_b:
        raise RuntimeError(f"chain number origins differ: {chain_a}={first} {chain_b}={first_b}")
    if first == 1:
        origin = "label_1_to_164"
        to_ui = lambda author: author - 87
    elif first == 88:
        origin = "author_88_to_251"
        to_ui = lambda author: author
    else:
        raise RuntimeError(f"unrecognized first residue number {first}")
    record["numbering"] = origin
    numbering["origin"] = origin
    numbering["first_display_number"] = first

    for pdb_chain, expected in SENTINELS.items():
        ui_chain = base.UI_CHAIN[pdb_chain]
        for ui_num, expect in expected.items():
            # Sentinels are UI numbers for origin 1. Convert through author.
            author = ui_num + 87 if first == 1 else ui_num
            seqid = to_ui(author) - first
            aa = base.residue_aa(page, ui_chain, seqid)
            if aa != expect:
                raise RuntimeError(
                    f"sentinel {ui_chain} display {to_ui(author)} is {aa}, expected {expect}"
                )
    record["sentinels_ok"] = ["A0:16=R", "A0:120=N", "B1:100=S", "B1:101=Y", "B1:103=E"]

    ui_sites = []
    for pdb_chain, authors in job["author_hotspots"].items():
        ui_chain = base.UI_CHAIN[pdb_chain]
        for author in authors:
            ui_num = to_ui(author)
            seqid = ui_num - first
            aa = base.residue_aa(page, ui_chain, seqid)
            expect = base.AUTHOR_AA[author]
            if aa != expect:
                raise RuntimeError(
                    f"{ui_chain} display {ui_num} (author {pdb_chain}{author}) is {aa}, expected {expect}"
                )
            ui_sites.append((ui_chain, ui_num, seqid, aa))
    if len(ui_sites) > 10:
        raise RuntimeError(f"refusing {len(ui_sites)} hotspots")
    record["ui_hotspots"] = [f"{chain}{num}{aa}" for chain, num, _seqid, aa in ui_sites]
    print(f"{job['account']} numbering={origin} n_hotspots={len(ui_sites)}", flush=True)

    base.select_full_chains(page, chain_a, chain_b, 163)
    counts = base.selected_counts(page)
    if counts.get(chain_a) != 164 or counts.get(chain_b) != 164:
        base.select_full_chains(page, chain_a, chain_b, 163)
        counts = base.selected_counts(page)
    if counts.get(chain_a) != 164 or counts.get(chain_b) != 164:
        raise RuntimeError(f"full-chain selection failed: {counts}")

    page.get_by_role("button", name="Crop target").click()
    page.wait_for_timeout(400)
    crop_text = base.popconfirm_text(page)
    print(f"{job['account']} crop dialog: {crop_text.replace(chr(10), ' | ')}", flush=True)
    if any(token in crop_text for token in ("must be in the range", "No residues", "Current length")):
        base.shot(page, OUT / f"{job['account']}_crop_error.png")
        raise RuntimeError("crop dialog blocked: " + crop_text.replace("\n", " | "))
    for chain_name, low, high in (
        (chain_a, first, first + 163),
        (chain_b, first, first + 163),
    ):
        covered = base.numbers_for_chain(crop_text, chain_name)
        if not set(range(low, high + 1)).issubset(covered):
            base.shot(page, OUT / f"{job['account']}_crop_error.png")
            raise RuntimeError(
                f"crop dialog for {chain_name} covers {len(covered)} residues, expected {low}-{high}"
            )
    page.locator(".crop-popconfirm").get_by_role("button", name="OK").click()
    page.wait_for_timeout(500)
    err = base.messages(page)
    if err:
        base.shot(page, OUT / f"{job['account']}_crop_error.png")
        raise RuntimeError("crop confirm error: " + err)

    for key in ("Shift", "Control", "Meta", "Alt"):
        page.keyboard.up(key)
    base.clear_selection(page)
    for chain, _num, seqid, _aa in ui_sites:
        if base.residue_selected(page, chain, seqid):
            continue
        click_seq(page, chain, seqid)
        page.wait_for_timeout(60)
    page.get_by_role("button", name="Specifying binding hotspot").click()
    page.wait_for_timeout(400)
    hot_text = base.popconfirm_text(page)
    print(f"{job['account']} hotspot dialog: {hot_text.replace(chr(10), ' | ')}", flush=True)
    record["hotspot_dialog"] = hot_text.replace("\n", " | ")
    for chain, num, _seqid, _aa in ui_sites:
        if num not in base.numbers_for_chain(hot_text, chain):
            base.shot(page, OUT / f"{job['account']}_hotspot_error.png")
            raise RuntimeError(f"hotspot dialog missing {chain}:{num}")
    page.locator(".hotspot-popconfirm").get_by_role("button", name="OK").click()
    page.wait_for_timeout(600)
    after = base.popconfirm_text(page) + " " + base.messages(page)
    if "0-10" in after or "can only be 0-10" in after:
        base.shot(page, OUT / f"{job['account']}_hotspot_limit.png")
        base.dismiss_overlays(page)
        record["status"] = "blocked"
        record["error"] = "The number of hotspots can only be 0-10."
        return record
    if "Hotspot must lie" in after or "must be in the range" in after:
        base.shot(page, OUT / f"{job['account']}_hotspot_error.png")
        record["status"] = "blocked"
        record["error"] = base.scrub(after)
        return record

    binder = page.locator("div.arco-form-item").filter(has_text="Binder length").locator("input").first
    got_len = base.set_named_input(binder, str(job["binder_length"]))
    if got_len != str(job["binder_length"]):
        raise RuntimeError(f"binder length stayed {got_len}")
    got_name = base.set_named_input(page.locator("#name_input"), job["job_name"])
    if got_name != job["job_name"]:
        raise RuntimeError(f"task name stayed {got_name}")
    record["model_seed"] = page.locator("#model_seed_input").input_value()
    state = page.evaluate(
        """() => {
          let req;
          webpackChunkprotenix.push([['statecheck_' + Date.now()], {}, (r) => { req = r; }]);
          const store = req(11370).ZR.getState();
          const pack = (obj) => Object.fromEntries(
            Object.entries(obj || {}).map(([key, value]) => [key, Array.isArray(value) ? value : value])
          );
          return {crop: pack(store.cropTarget), hotspot: pack(store.specifyHotspot)};
        }"""
    )
    expected_span = list(range(first, first + 164))
    for chain_name in (chain_a, chain_b):
        if list(state["crop"].get(chain_name, [])) != expected_span:
            raise RuntimeError(f"stored crop for {chain_name} is not the full observed chain")
    expected_hot = {}
    for chain, num, _seqid, _aa in ui_sites:
        expected_hot.setdefault(chain, []).append(num)
    for chain_name, nums in expected_hot.items():
        got = sorted(int(value) for value in state["hotspot"].get(chain_name, []))
        if got != sorted(nums):
            raise RuntimeError(f"stored hotspots for {chain_name} are {got} expected {sorted(nums)}")

    page.get_by_role("button", name="Generate").click()
    modal = page.locator(".arco-modal").filter(has_text="Submit the task")
    modal.wait_for(timeout=15000)
    preview = base.scrub(modal.inner_text())
    if job["job_name"] not in preview or str(job["binder_length"]) not in preview:
        base.shot(page, OUT / f"{job['account']}_preview_mismatch.png")
        modal.get_by_role("button", name="Cancel").click()
        raise RuntimeError("confirmation dialog missing task name or binder length")
    ok_button = base.wait_turnstile_ok(page)
    submit_body = ""
    try:
        with page.expect_response(
            lambda response: "/api/design/submit" in response.url and response.request.method == "POST",
            timeout=60000,
        ) as submitted_response:
            ok_button.click()
        submit_body = base.scrub(submitted_response.value.text()[:2000])
    except Exception as exc:  # noqa: BLE001
        submit_body = "no submit response: " + type(exc).__name__
    page.wait_for_timeout(1000)
    blob = base.messages(page) + " " + base.scrub(page.inner_text("body"))[:1500]
    code_ok = '"code":200' in submit_body.replace(" ", "") or '"code": 200' in submit_body
    submitted = "Submitted successfully" in blob or code_ok
    if not submitted:
        base.shot(page, OUT / f"{job['account']}_submit_error.png")
        record["status"] = "blocked"
        record["error"] = (base.messages(page) or blob or "no submission confirmation")[:500]
        record["submit_response"] = submit_body[:500]
        return record
    success_ok = page.locator(".arco-modal").filter(has_text="Submitted successfully").get_by_role(
        "button", name="OK"
    )
    if success_ok.count():
        success_ok.first.click()
        page.wait_for_timeout(300)
    row = None
    raw_status = ""
    for _ in range(20):
        row = base.find_job(page, job["job_name"])
        if row:
            raw_status = base.job_status_of(row)
            normalized = base.normalize_status(raw_status)
            if normalized in {"Running", "Queued", "Succeeded", "Failed"}:
                break
        page.wait_for_timeout(1500)
    record["design_history_url"] = base.screenshot_history(page, job["screenshot"])
    if row:
        record["status_raw"] = raw_status
        record["status"] = base.normalize_status(raw_status)
        task_id = base.job_id_of(row)
        if task_id:
            record["task_id"] = task_id
    else:
        record["status"] = "submitted_unlisted"
    print(f"{job['account']} {job['job_name']} -> {record['status']} raw={record.get('status_raw','')}", flush=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--account", action="append", default=[])
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()
    if not DIMER.is_file():
        print("missing pdb", DIMER.name)
        return 1
    selected = []
    for job in JOBS:
        if args.account and job["account"] not in args.account:
            continue
        if args.only and job["job_name"] not in args.only:
            continue
        selected.append(job)
    if not selected:
        print("no jobs selected")
        return 1
    # The two jobs on one account share a browser and must stay serial.
    accounts = []
    for job in selected:
        if job["account"] not in accounts:
            accounts.append(job["account"])
    if len(accounts) != 1:
        print("run one account per process")
        return 1
    base.click_seq = click_seq
    results = []
    numbering = {}
    account = accounts[0]
    port = selected[0]["port"]
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        page = base.pick_page(browser)
        try:
            base.assert_logged_in(page)
        except Exception as exc:  # noqa: BLE001
            print(account, "ERROR", base.scrub(str(exc)), flush=True)
            return 1
        if not base.webgl_ok(page):
            print(account, "ERROR WebGL unavailable", flush=True)
            return 1
        for job in selected:
            print(f"---- {job['account']} :{job['port']} {job['job_name']} ----", flush=True)
            try:
                results.append(submit_one(page, job, numbering))
            except Exception as exc:  # noqa: BLE001
                message = base.scrub(str(exc))
                print(f"{job['account']} ERROR {message}", flush=True)
                try:
                    base.shot(page, OUT / f"{job['account']}_{job['job_name']}_error.png")
                except Exception:
                    pass
                results.append(
                    annotate(
                        {
                            "account": job["account"],
                            "port": job["port"],
                            "job_name": job["job_name"],
                            "design_history_url": base.HISTORY_URL,
                            "status": "error",
                            "error": message,
                            "binder_length": job["binder_length"],
                            "mode": "extended",
                        },
                        job,
                    )
                )
    dest = OUT / f"submit_result_{account}.json"
    dest.write_text(json.dumps(base.scrub_obj(results), indent=2, ensure_ascii=False) + "\n")
    print("wrote", dest.name, flush=True)
    ok = {"Running", "Queued", "Succeeded", "Submitted"}
    return 0 if results and all(row.get("status") in ok for row in results) else 2


if __name__ == "__main__":
    sys.exit(main())
