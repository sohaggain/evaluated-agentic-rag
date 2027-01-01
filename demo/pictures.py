"""Asks the demo's questions in a real browser. Fails if an answer is not the expected one."""

import os
import pathlib

from playwright.sync_api import sync_playwright

QUESTIONS = {
    "two-documents": ("Who approves a repair of 200 euros for a bike rented in Ashford?", "Nandakumar"),
    "three-facts": ("When does the shop that keeps the spare batteries close?", "19:00"),
    "no-answer": ("What is the salary of the mechanic in Lowmere?", "I don’t know."),
}

out = pathlib.Path("pictures")
out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch()
    for width, scale in ((1000, 2), (375, 2)):
        page = browser.new_page(viewport={"width": width, "height": 700}, device_scale_factor=scale)
        page.goto("http://127.0.0.1:8000/")
        page.get_by_label("Token").fill(os.environ["TOKEN"])
        page.get_by_role("button", name="Open").click()
        for name, (question, expected) in QUESTIONS.items():
            page.get_by_label("Question").fill(question)
            page.get_by_role("button", name="Ask").click()
            page.locator("#view").wait_for(timeout=600_000)
            text = page.locator("main").inner_text()
            print(f"--- {name}, {width} px\n{text}\n", flush=True)
            page.screenshot(path=out / f"{name}-{width}.png", full_page=True)
            assert expected in text, name
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "the page is too wide"
            if width == 375:
                break
