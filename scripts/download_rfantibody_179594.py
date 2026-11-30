# -*- coding: utf-8 -*-
import os
import sys
from playwright.sync_api import sync_playwright

dest_dir = '/root/autodl-tmp/changjiang/other_tracks/track02_tnfa/runs/rfantibody_179594'
os.makedirs(dest_dir, exist_ok=True)
dest_path = os.path.join(dest_dir, 'rfantibody-results.zip')

print("Connecting to AsterFire...")
with sync_playwright() as p:
    browser = p.chromium.connect_over_cdp('http://127.0.0.1:9225')
    for c in browser.contexts:
        for page in c.pages:
            if '179594' in page.url:
                print("Found page:", page.url)
                # First ensure '文件' tab is active
                btn_file = page.locator('button', has_text='文件').first
                if btn_file:
                    btn_file.click()
                    page.wait_for_timeout(1000)
                
                div = page.locator('div.cursor-pointer', has_text='rfantibody-results.zip').first
                print("Clicking file row...")
                div.click()
                page.wait_for_timeout(1500)
                
                # Check for download button or download link
                # Find all buttons in the preview pane
                download_btns = page.locator('button', has_text='下载').all()
                print(f"Found {len(download_btns)} download button(s)")
                if download_btns:
                    target_btn = download_btns[-1]
                    print("Clicking download button and waiting for download event...")
                    with page.expect_download(timeout=60000) as download_info:
                        target_btn.click()
                    download = download_info.value
                    download.save_as(dest_path)
                    print("Download SUCCESS! Size:", os.path.getsize(dest_path))
                else:
                    print("Download button not found!")
    browser.close()
