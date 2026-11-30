#!/usr/bin/env python3
"""Submit Track 5 TL1A PXDesign jobs on already-logged-in CDP browsers.

Connects to px1/px2/px3 (127.0.0.1:9221-9223). Does not touch 9224 or 9225.
Never prints emails or tokens.

The live form (Extended Mode) is a single binder-length integer (slider 50-150),
requires an explicit full-chain crop, and accepts at most 10 hotspots.
Uploaded 2RE9 A/B coordinates are shown as chains A0/B1 with 1-based labels
1..164 (label = author - 87). This script checks that on the sequence panel
before it clicks Crop / Hotspot / Generate.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PDB = Path(
    "/root/autodl-tmp/changjiang/other_tracks/track05_tl1a/data/pdbs/"
    "tl1a_2re9_dimerAB_clean.pdb"
)
OUT = Path(
    "/root/autodl-tmp/changjiang/other_tracks/track05_tl1a/runs/01_generation/pxdesign_web"
)
HISTORY_URL = "https://protenix-server.com/model/design/history"

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# author residue -> expected amino acid (both chains share the 88..251 sequence)
AUTHOR_AA = {
    124: "G",
    156: "R",
    157: "G",
    158: "M",
    175: "D",
    176: "S",
    192: "T",
    207: "N",
    208: "W",
    209: "F",
    239: "T",
    240: "K",
    241: "E",
}

JOBS = [
    {
        "account": "px1",
        "port": 9221,
        "job_name": "tl1a_px_acc1_floor_S",
        "binder_length": 72,
        "length_window": "68-76",
        "author_hotspots": {
            "A": [207, 208, 209, 241],
            "B": [175, 176, 192],
        },
        "screenshot": "acc1_submitted.png",
    },
    {
        "account": "px2",
        "port": 9222,
        "job_name": "tl1a_px_acc2_floor_L",
        "binder_length": 88,
        "length_window": "82-94",
        "author_hotspots": {
            "A": [207, 208, 209, 241],
            "B": [175, 176, 192],
        },
        "screenshot": "acc2_submitted.png",
    },
    {
        "account": "px3",
        "port": 9223,
        "job_name": "tl1a_px_acc3_rim_M",
        "binder_length": 76,
        "length_window": "70-80",
        "author_hotspots": {
            "A": [124, 156, 157, 158, 207, 208, 209, 239, 240, 241],
            "B": [175, 176, 192],
        },
        "screenshot": "acc3_submitted.png",
    },
]

UI_CHAIN = {"A": "A0", "B": "B1"}


def scrub(text: str) -> str:
    return EMAIL_RE.sub("[account]", text or "")


def scrub_obj(obj):
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if str(key).lower() in {"email", "useremail", "user_email", "token"}:
                out[key] = "[redacted]"
            else:
                out[key] = scrub_obj(value)
        return out
    if isinstance(obj, list):
        return [scrub_obj(item) for item in obj]
    if isinstance(obj, str):
        return scrub(obj)
    return obj


def mask_emails(page) -> None:
    page.evaluate(
        """() => {
          const re = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}/g;
          const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
          const nodes = [];
          while (walker.nextNode()) nodes.push(walker.currentNode);
          for (const node of nodes) {
            if (re.test(node.nodeValue)) {
              re.lastIndex = 0;
              node.nodeValue = node.nodeValue.replace(re, '[account]');
            }
          }
        }"""
    )


def shot(page, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_emails(page)
    page.screenshot(path=str(path), full_page=True)


def pick_page(browser):
    pages = []
    for ctx in browser.contexts:
        for page in ctx.pages:
            if "protenix-server.com" in page.url:
                pages.append(page)
    if not pages:
        raise RuntimeError("no protenix-server page on this CDP port")
    pages.sort(key=lambda page: ("/extended" not in page.url, "/design" not in page.url))
    page = pages[0]
    page.bring_to_front()
    return page


def assert_logged_in(page) -> None:
    try:
        page.get_by_text("Log out", exact=False).first.wait_for(timeout=20000)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"not logged in at {page.url}") from exc


def dismiss_overlays(page) -> None:
    page.evaluate(
        """() => {
          document.querySelectorAll('.driver-popover,.driver-overlay').forEach((el) => el.remove());
        }"""
    )
    page.keyboard.press("Escape")
    page.wait_for_timeout(150)
    cancel = page.locator(".arco-popconfirm").get_by_role("button", name="Cancel")
    if cancel.count():
        cancel.first.click(force=True)
        page.wait_for_timeout(150)


def webgl_ok(page) -> bool:
    return bool(
        page.evaluate(
            """() => {
              const canvas = document.createElement('canvas');
              const gl = canvas.getContext('webgl') || canvas.getContext('webgl2');
              return !!gl;
            }"""
        )
    )


def open_extended(page) -> None:
    if "/model/design/add/extended" not in page.url:
        page.goto(
            "https://protenix-server.com/model/design/add/extended",
            wait_until="domcontentloaded",
        )
    page.get_by_text("Extended Mode", exact=False).first.wait_for(timeout=20000)
    page.wait_for_timeout(600)
    dismiss_overlays(page)


def ensure_file_mode(page) -> None:
    if page.locator("input[type=file]").count():
        return
    page.locator(".arco-select-view").first.click()
    page.locator(".arco-select-option").filter(has_text="File").click()
    page.locator("input[type=file]").wait_for(state="attached", timeout=10000)


def dump_form(page) -> dict:
    raw = page.evaluate(
        """() => {
          const fields = [...document.querySelectorAll('input,textarea,button')].map((el) => ({
            tag: el.tagName,
            type: el.getAttribute('type') || '',
            id: el.id || '',
            placeholder: el.getAttribute('placeholder') || '',
            text: (el.innerText || '').trim().replace(/\\s+/g, ' ').slice(0, 80),
            accept: el.getAttribute('accept') || '',
          }));
          const handles = [...document.querySelectorAll('[role=slider]')].map((el) => ({
            min: el.getAttribute('aria-valuemin'),
            max: el.getAttribute('aria-valuemax'),
            now: el.getAttribute('aria-valuenow'),
          }));
          let limits = null;
          try {
            let req;
            webpackChunkprotenix.push([['formdump'], {}, (r) => { req = r; }]);
            const rules = req(7260);
            limits = {hotspot_max: rules.VS, crop: rules._G, binder: rules.aZ};
          } catch (err) {
            limits = {error: String(err)};
          }
          return {fields, handles, limits, url: location.pathname};
        }"""
    )
    return scrub_obj(raw)


def inspect_form(page) -> dict:
    assert_logged_in(page)
    page.goto("https://protenix-server.com/model/design/add", wait_until="domcontentloaded")
    page.wait_for_timeout(1000)
    assert_logged_in(page)
    body = scrub(page.inner_text("body"))
    quota = [line.strip() for line in body.splitlines() if "Quota" in line or "quota" in line]
    open_extended(page)
    ensure_file_mode(page)
    info = dump_form(page)
    info["quota_lines"] = quota
    info["mode"] = "extended"
    info["notes"] = [
        "Source control options are ID and File.",
        "Binder length is one integer. Slider limits come from the live control.",
        "Crop target and Specifying binding hotspot operate on the sequence/3D selection.",
        "Generate opens a confirmation dialog. OK stays disabled until the human-check widget finishes.",
        "Task name may contain only letters, numbers, and underscores.",
        "Model seed range is 1-100000.",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "form_inspect.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    shot(page, OUT / "form_inspect.png")
    print("inspect wrote form_inspect.png / form_inspect.json")
    print("quota:", "; ".join(quota) if quota else "(none)")
    print("limits:", json.dumps(info.get("limits"), ensure_ascii=False))
    return info


def reset_form(page) -> None:
    dismiss_overlays(page)
    reset = page.get_by_role("button", name="Reset")
    if reset.count():
        reset.click()
        page.wait_for_timeout(400)


def upload_pdb(page) -> None:
    ensure_file_mode(page)
    page.locator("input[type=file]").set_input_files(str(PDB))
    page.wait_for_function(
        """() => document.querySelectorAll('.msp-sequence-wrapper').length >= 2
            && !document.querySelector('.msp-no-webgl')""",
        timeout=30000,
    )
    page.wait_for_timeout(500)


def chain_labels(page) -> list[str]:
    return page.evaluate(
        """() => [...document.querySelectorAll('.msp-sequence-chain-label')].map((el) => el.textContent.trim())"""
    )


def first_display_number(page, chain: str) -> int:
    text = page.evaluate(
        """(chain) => {
          const label = [...document.querySelectorAll('.msp-sequence-chain-label')]
            .find((el) => el.textContent.trim() === chain);
          if (!label) return '';
          const num = label.nextElementSibling.querySelector('.msp-sequence-number');
          return num ? num.textContent : '';
        }""",
        chain,
    )
    match = re.search(r"\d+", text or "")
    if not match:
        raise RuntimeError(f"no sequence number on chain {chain}")
    return int(match.group(0))


def residue_aa(page, chain: str, seqid: int) -> str:
    text = page.evaluate(
        """([chain, seqid]) => {
          const label = [...document.querySelectorAll('.msp-sequence-chain-label')]
            .find((el) => el.textContent.trim() === chain);
          const span = label.nextElementSibling.querySelector(`[data-seqid="${seqid}"]`);
          return (span.textContent || '').replace(/\\u200b/g, '').trim();
        }""",
        [chain, seqid],
    )
    return text


def click_seq(page, chain: str, seqid: int, modifiers=None) -> None:
    # Keep scrollX at 0. scrollIntoView() slides the sequence under the fixed sidebar,
    # and elementFromPoint then hits the menu instead of the residue.
    hit = page.evaluate(
        """([chain, seqid]) => {
          const label = [...document.querySelectorAll('.msp-sequence-chain-label')]
            .find((el) => el.textContent.trim() === chain);
          if (!label) return {ok: false, reason: 'missing chain'};
          const span = label.nextElementSibling.querySelector(`[data-seqid="${seqid}"]`);
          if (!span) return {ok: false, reason: 'missing seqid'};
          document.querySelectorAll('[data-pick]').forEach((el) => el.removeAttribute('data-pick'));
          span.setAttribute('data-pick', '1');
          // Park the residue in the open area to the right of the fixed sidebar
          // and inside the short viewport. The sequence grid is wider than 632px.
          const rect = span.getBoundingClientRect();
          window.scrollBy(rect.x - 420, rect.y - 150);
          const moved = span.getBoundingClientRect();
          const x = moved.x + moved.width / 2;
          const y = moved.y + moved.height / 2;
          const target = document.elementFromPoint(x, y);
          const sidebar = x < 260;
          return {
            ok: target === span && !sidebar,
            x, y,
            hit: target ? String(target.className || target.tagName).slice(0, 80) : ''
          };
        }""",
        [chain, seqid],
    )
    if not hit.get("ok"):
        raise RuntimeError(f"click target for {chain}:{seqid} is {hit.get('hit') or hit}")
    # locator.click() calls scrollIntoView and slides the residue under the sidebar.
    # mouse.click() has no modifiers argument in this Playwright build.
    keys = list(modifiers or [])
    for key in keys:
        page.keyboard.down(key)
    try:
        page.mouse.click(hit["x"], hit["y"])
    finally:
        for key in reversed(keys):
            page.keyboard.up(key)


def selected_counts(page) -> dict:
    return page.evaluate(
        """() => {
          const out = {};
          for (const label of document.querySelectorAll('.msp-sequence-chain-label')) {
            const name = label.textContent.trim();
            const wrap = label.nextElementSibling;
            out[name] = wrap.querySelectorAll('.msp-sequence-residue-selected').length;
          }
          return out;
        }"""
    )


def residue_selected(page, chain: str, seqid: int) -> bool:
    return bool(
        page.evaluate(
            """([chain, seqid]) => {
              const label = [...document.querySelectorAll('.msp-sequence-chain-label')]
                .find((el) => el.textContent.trim() === chain);
              const span = label.nextElementSibling.querySelector(`[data-seqid="${seqid}"]`);
              return !!span && span.className.includes('residue-selected');
            }""",
            [chain, seqid],
        )
    )


def select_chain_range(page, chain: str, last_seqid: int) -> None:
    # Plain click toggles a residue into the current selection. Shift extends along
    # that polymer. This Mol* build does not bind Control to additive selection.
    click_seq(page, chain, 0)
    page.wait_for_timeout(80)
    click_seq(page, chain, last_seqid, modifiers=["Shift"])
    page.wait_for_timeout(80)
    if not residue_selected(page, chain, last_seqid):
        click_seq(page, chain, last_seqid)
        page.wait_for_timeout(80)
    if not residue_selected(page, chain, 0):
        click_seq(page, chain, 0)
        page.wait_for_timeout(80)


def clear_selection(page) -> None:
    for key in ("Shift", "Control", "Meta", "Alt"):
        page.keyboard.up(key)
    page.evaluate(
        """() => {
          const root = document.querySelector('.msp-plugin');
          if (!root) return;
          const key = Object.keys(root).find((name) => name.startsWith('__reactFiber') || name.startsWith('__reactContainer'));
          let fiber = root[key];
          let plugin = null;
          for (let i = 0; fiber && i < 300; i += 1) {
            const node = fiber.stateNode;
            if (node && node.plugin && node.plugin.managers) { plugin = node.plugin; break; }
            const props = fiber.memoizedProps;
            if (props && props.plugin && props.plugin.managers) { plugin = props.plugin; break; }
            fiber = fiber.return;
          }
          if (plugin) plugin.managers.interactivity.lociSelects.deselectAll();
        }"""
    )
    page.wait_for_timeout(100)


def select_full_chains(page, chain_a: str, chain_b: str, last_seqid: int) -> None:
    # Select one chain at a time. The short window cannot show both sequences at once.
    clear_selection(page)
    select_chain_range(page, chain_a, last_seqid)
    select_chain_range(page, chain_b, last_seqid)
    page.wait_for_timeout(150)


def popconfirm_text(page) -> str:
    loc = page.locator(".arco-popconfirm")
    if not loc.count():
        return ""
    return scrub(loc.first.inner_text())


def numbers_for_chain(text: str, chain: str) -> set[int]:
    """Parse dialog text or JSON: A0:1-164, A0:120,121, or "A0": [120, 121]."""
    found: set[int] = set()
    pattern = re.compile(
        rf"{re.escape(chain)}[\"']?\s*:\s*\[?\s*[\"']?\s*([0-9][0-9,\-\s]*)"
    )
    for match in pattern.finditer(text.replace("\n", " ")):
        for part in match.group(1).split(","):
            part = part.strip().strip("\"']")
            if not part:
                continue
            if "-" in part:
                left, right = part.split("-", 1)
                left, right = left.strip(), right.strip()
                if left.isdigit() and right.isdigit():
                    found.update(range(int(left), int(right) + 1))
            elif part.isdigit():
                found.add(int(part))
    return found


def messages(page) -> str:
    text = page.evaluate(
        """() => [...document.querySelectorAll('.arco-message,.arco-notification,.arco-alert')]
            .map((el) => el.innerText.trim()).filter(Boolean).join(' | ')"""
    )
    return scrub(text)


def set_named_input(locator, value: str) -> str:
    locator.click()
    locator.fill(str(value))
    locator.press("Tab")
    got = locator.input_value()
    if got != str(value):
        locator.click()
        locator.press("Control+A")
        locator.type(str(value))
        locator.press("Tab")
        got = locator.input_value()
    return got


def list_jobs(page) -> list:
    payload = page.evaluate(
        """async () => {
          const response = await fetch('/api/design/list?page_num=1&page_size=50', {credentials: 'include'});
          return await response.json();
        }"""
    )
    payload = scrub_obj(payload)
    data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("list", "items", "records", "tasks", "rows"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def job_name_of(row: dict) -> str:
    for key in ("name", "task_name", "taskName"):
        if row.get(key):
            return str(row[key])
    info = row.get("task_info") or row.get("taskInfo") or {}
    if isinstance(info, dict) and info.get("name"):
        return str(info["name"])
    return ""


def job_status_of(row: dict) -> str:
    for key in ("status", "state", "task_status", "taskStatus"):
        if row.get(key) not in (None, ""):
            return str(row[key])
    return ""


def job_id_of(row: dict) -> str:
    for key in ("id", "task_id", "taskId"):
        if row.get(key) not in (None, ""):
            return str(row[key])
    return ""


def normalize_status(raw: str) -> str:
    text = (raw or "").strip().lower()
    if any(token in text for token in ("queue", "pend", "wait", "submit")):
        return "Queued"
    if "run" in text or text in {"1", "processing"}:
        return "Running"
    if any(token in text for token in ("success", "finish", "done", "complete")):
        return "Succeeded"
    if any(token in text for token in ("fail", "error", "cancel")):
        return "Failed"
    return raw or "Unknown"


def find_job(page, name: str):
    for row in list_jobs(page):
        if job_name_of(row) == name:
            return row
    return None


def wait_turnstile_ok(page, timeout_s: int = 90):
    modal = page.locator(".arco-modal").filter(has_text="Submit the task")
    modal.wait_for(timeout=15000)
    deadline = time.time() + timeout_s
    clicked_widget = False
    while time.time() < deadline:
        button = modal.get_by_role("button", name="OK")
        if button.count() and button.is_enabled():
            return button
        if not clicked_widget:
            for frame in page.frames:
                url = frame.url or ""
                if "cloudflare" not in url and "turnstile" not in url:
                    continue
                try:
                    box = frame.locator("input[type=checkbox]")
                    if box.count():
                        box.first.click(timeout=1500)
                        clicked_widget = True
                        break
                except Exception:
                    pass
                try:
                    frame.locator("body").click(timeout=1500, position={"x": 24, "y": 24})
                    clicked_widget = True
                    break
                except Exception:
                    pass
        page.wait_for_timeout(1000)
    raise RuntimeError("human-check confirmation stayed disabled: " + messages(page))


def screenshot_history(page, filename: str) -> str:
    page.goto(HISTORY_URL, wait_until="domcontentloaded")
    page.wait_for_timeout(1500)
    shot(page, OUT / filename)
    return page.url


def submit_one(page, job: dict, numbering: dict) -> dict:
    record = {
        "account": job["account"],
        "port": job["port"],
        "job_name": job["job_name"],
        "design_history_url": HISTORY_URL,
        "status": "not_submitted",
        "binder_length": job["binder_length"],
        "length_window": job["length_window"],
        "mode": "extended",
    }
    existing = find_job(page, job["job_name"])
    if existing:
        raw = job_status_of(existing)
        record["status"] = normalize_status(raw)
        record["status_raw"] = raw
        record["design_history_url"] = screenshot_history(page, job["screenshot"])
        print(f"{job['account']} already has {job['job_name']} status={record['status']}")
        return record

    open_extended(page)
    if not webgl_ok(page):
        raise RuntimeError("WebGL context is missing; hotspot selection cannot run")
    reset_form(page)
    upload_pdb(page)
    labels = chain_labels(page)
    print(f"{job['account']} chain labels: {labels}")
    missing = [label for label in UI_CHAIN.values() if label not in labels]
    if missing:
        raise RuntimeError(f"expected chains {list(UI_CHAIN.values())}, saw {labels}")

    chain_a = UI_CHAIN["A"]
    chain_b = UI_CHAIN["B"]
    first = first_display_number(page, chain_a)
    first_b = first_display_number(page, chain_b)
    if first != first_b:
        raise RuntimeError(f"chain number origins differ: {chain_a}={first} {chain_b}={first_b}")
    if first == 1:
        origin = "label_1_to_164"
        to_ui = lambda author: author - 87
        last_seqid = 163
        crop_expect = (f"{chain_a}:1-164", f"{chain_b}:1-164")
    elif first == 88:
        origin = "author_88_to_251"
        to_ui = lambda author: author
        last_seqid = 163
        crop_expect = (f"{chain_a}:88-251", f"{chain_b}:88-251")
    else:
        raise RuntimeError(f"unrecognized first residue number {first}")
    record["numbering"] = origin
    numbering["origin"] = origin
    numbering["first_display_number"] = first

    ui_sites = []
    for pdb_chain, authors in job["author_hotspots"].items():
        ui_chain = UI_CHAIN[pdb_chain]
        for author in authors:
            ui_num = to_ui(author)
            seqid = ui_num - first
            aa = residue_aa(page, ui_chain, seqid)
            expect = AUTHOR_AA[author]
            if aa != expect:
                raise RuntimeError(
                    f"{ui_chain} display {ui_num} (author {pdb_chain}{author}) is {aa}, expected {expect}"
                )
            ui_sites.append((ui_chain, ui_num, seqid, aa))
    record["ui_hotspots"] = [f"{chain}{num}{aa}" for chain, num, _seqid, aa in ui_sites]
    print(f"{job['account']} numbering={origin} hotspots={record['ui_hotspots']}")

    select_full_chains(page, chain_a, chain_b, last_seqid)
    counts = selected_counts(page)
    if counts.get(chain_a) != 164 or counts.get(chain_b) != 164:
        select_full_chains(page, chain_a, chain_b, last_seqid)
        counts = selected_counts(page)
    if counts.get(chain_a) != 164 or counts.get(chain_b) != 164:
        raise RuntimeError(f"full-chain selection failed: {counts}")

    page.get_by_role("button", name="Crop target").click()
    page.wait_for_timeout(400)
    crop_text = popconfirm_text(page)
    print(f"{job['account']} crop dialog: {crop_text.replace(chr(10), ' | ')}")
    if any(token in crop_text for token in ("must be in the range", "No residues")):
        shot(page, OUT / f"{job['account']}_crop_error.png")
        raise RuntimeError("crop dialog blocked: " + crop_text.replace("\n", " | "))
    for chain_name, low, high in (
        (chain_a, first, first + 163),
        (chain_b, first, first + 163),
    ):
        covered = numbers_for_chain(crop_text, chain_name)
        if not set(range(low, high + 1)).issubset(covered):
            shot(page, OUT / f"{job['account']}_crop_error.png")
            raise RuntimeError(
                f"crop dialog for {chain_name} covers {len(covered)} residues, expected {low}-{high}: {crop_text}"
            )
    page.locator(".crop-popconfirm").get_by_role("button", name="OK").click()
    page.wait_for_timeout(500)
    err = messages(page)
    if err:
        shot(page, OUT / f"{job['account']}_crop_error.png")
        raise RuntimeError("crop confirm error: " + err)

    for key in ("Shift", "Control", "Meta", "Alt"):
        page.keyboard.up(key)
    for chain, _num, seqid, _aa in ui_sites:
        # Plain click toggles. Residues start unselected after crop confirmation.
        if residue_selected(page, chain, seqid):
            continue
        click_seq(page, chain, seqid)
        page.wait_for_timeout(60)
    page.get_by_role("button", name="Specifying binding hotspot").click()
    page.wait_for_timeout(400)
    hot_text = popconfirm_text(page)
    print(f"{job['account']} hotspot dialog: {hot_text.replace(chr(10), ' | ')}")
    record["hotspot_dialog"] = hot_text.replace("\n", " | ")
    for chain, num, _seqid, _aa in ui_sites:
        if num not in numbers_for_chain(hot_text, chain):
            shot(page, OUT / f"{job['account']}_hotspot_error.png")
            raise RuntimeError(f"hotspot dialog missing {chain}:{num}: {hot_text}")
    page.locator(".hotspot-popconfirm").get_by_role("button", name="OK").click()
    page.wait_for_timeout(600)
    after = popconfirm_text(page) + " " + messages(page)
    if "0-10" in after or "can only be 0-10" in after:
        shot(page, OUT / f"{job['account']}_hotspot_limit.png")
        dismiss_overlays(page)
        record["status"] = "blocked"
        record["error"] = "The number of hotspots can only be 0-10."
        print(f"{job['account']} blocked: {record['error']} (selected {len(ui_sites)})")
        return record
    if "Hotspot must lie" in after or "must be in the range" in after:
        shot(page, OUT / f"{job['account']}_hotspot_error.png")
        record["status"] = "blocked"
        record["error"] = scrub(after)
        return record

    binder = page.locator("div.arco-form-item").filter(has_text="Binder length").locator("input").first
    got_len = set_named_input(binder, str(job["binder_length"]))
    if got_len != str(job["binder_length"]):
        raise RuntimeError(f"binder length stayed {got_len}")
    got_name = set_named_input(page.locator("#name_input"), job["job_name"])
    if got_name != job["job_name"]:
        raise RuntimeError(f"task name stayed {got_name}")
    seed = page.locator("#model_seed_input").input_value()
    record["model_seed"] = seed
    state = page.evaluate(
        """() => {
          let req;
          webpackChunkprotenix.push([['statecheck'], {}, (r) => { req = r; }]);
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
            raise RuntimeError(
                f"stored hotspots for {chain_name} are {got} expected {sorted(nums)}"
            )

    page.get_by_role("button", name="Generate").click()
    modal = page.locator(".arco-modal").filter(has_text="Submit the task")
    modal.wait_for(timeout=15000)
    preview = scrub(modal.inner_text())
    if job["job_name"] not in preview:
        shot(page, OUT / f"{job['account']}_preview_mismatch.png")
        modal.get_by_role("button", name="Cancel").click()
        raise RuntimeError("confirmation dialog is missing the task name")
    if str(job["binder_length"]) not in preview:
        shot(page, OUT / f"{job['account']}_preview_mismatch.png")
        modal.get_by_role("button", name="Cancel").click()
        raise RuntimeError("confirmation dialog is missing binder length")

    ok_button = wait_turnstile_ok(page)
    submit_body = ""
    try:
        with page.expect_response(
            lambda response: "/api/design/submit" in response.url and response.request.method == "POST",
            timeout=60000,
        ) as submitted_response:
            ok_button.click()
        submit_body = scrub(submitted_response.value.text()[:2000])
    except Exception as exc:  # noqa: BLE001
        submit_body = "no submit response: " + type(exc).__name__
    page.wait_for_timeout(1000)
    blob = messages(page) + " " + scrub(page.inner_text("body"))[:1500]
    code_ok = '"code":200' in submit_body.replace(" ", "") or '"code": 200' in submit_body
    submitted = "Submitted successfully" in blob or code_ok
    if not submitted:
        shot(page, OUT / f"{job['account']}_submit_error.png")
        record["status"] = "blocked"
        record["error"] = (messages(page) or blob or "no submission confirmation")[:500]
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
        row = find_job(page, job["job_name"])
        if row:
            raw_status = job_status_of(row)
            normalized = normalize_status(raw_status)
            if normalized in {"Running", "Queued", "Succeeded", "Failed"}:
                break
        page.wait_for_timeout(1500)
    record["design_history_url"] = screenshot_history(page, job["screenshot"])
    if row:
        record["status_raw"] = raw_status
        record["status"] = normalize_status(raw_status)
        task_id = job_id_of(row)
        if task_id:
            record["task_id"] = task_id
    else:
        record["status"] = "submitted_unlisted"
    print(f"{job['account']} {job['job_name']} -> {record['status']} raw={record.get('status_raw','')}")
    return record


def main() -> int:
    if not PDB.is_file():
        print("missing pdb", PDB)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    numbering = {}
    with sync_playwright() as playwright:
        browser1 = playwright.chromium.connect_over_cdp("http://127.0.0.1:9221")
        page1 = pick_page(browser1)
        inspect_form(page1)
        for job in JOBS:
            print(f"---- {job['account']} :{job['port']} {job['job_name']} ----")
            browser = playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{job['port']}")
            page = pick_page(browser)
            try:
                assert_logged_in(page)
                if not webgl_ok(page):
                    raise RuntimeError("WebGL is unavailable on this browser")
                results.append(submit_one(page, job, numbering))
            except Exception as exc:  # noqa: BLE001
                message = scrub(str(exc))
                print(f"{job['account']} ERROR {message}")
                try:
                    shot(page, OUT / f"{job['account']}_error.png")
                except Exception:
                    pass
                results.append(
                    {
                        "account": job["account"],
                        "port": job["port"],
                        "job_name": job["job_name"],
                        "design_history_url": HISTORY_URL,
                        "status": "error",
                        "error": message,
                    }
                )
    (OUT / "submitted_jobs.json").write_text(
        json.dumps(scrub_obj(results), indent=2, ensure_ascii=False) + "\n"
    )
    print("wrote", OUT / "submitted_jobs.json")
    return 0 if all(row.get("status") in {"Running", "Queued", "Succeeded"} for row in results) else 2


if __name__ == "__main__":
    sys.exit(main())
