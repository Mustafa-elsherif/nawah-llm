"""Exercise the public build on desktop and mobile, without external services."""

import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from playwright.sync_api import sync_playwright


def exercise(page, width):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(12000)
    page.goto(f"http://127.0.0.1:{http.server_port}/", wait_until="networkidle")
    page.select_option("#temp", "0")  # the most likely token each time, so two runs agree
    page.click("#go")
    page.locator("#stats").filter(has_text="رموز").wait_for()
    first = page.inner_text("#result")
    assert len(first.strip()) > 10
    assert page.locator("#choices progress").count() == 5
    page.click("#go")
    page.locator("#stats").filter(has_text="رموز").wait_for()
    assert first == page.inner_text("#result")
    page.fill("#q", " ")
    page.click("#go")
    page.locator("#status").filter(has_text="أقصر").wait_for()
    page.fill("#q", "وفيها توفي")
    page.click("#go")
    page.locator("#stats").filter(has_text="رموز").wait_for()
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    assert not errors, errors
    assert page.evaluate("document.fonts.check('600 30px Kufi')")
    assert page.evaluate("document.querySelector('.nile img').naturalWidth") > 0


if __name__ == "__main__":
    handler = partial(SimpleHTTPRequestHandler, directory="_site")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as http:
        Thread(target=http.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL") or None)
                for size in [(390, 844), (1280, 900)]:
                    tab = browser.new_page(
                        viewport=dict(zip(("width", "height"), size, strict=True))
                    )
                    exercise(tab, size[0])
                    print("Passed", size)
                    tab.close()
                browser.close()
        finally:
            http.shutdown()
