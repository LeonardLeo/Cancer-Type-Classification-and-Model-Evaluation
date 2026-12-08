"""Exercise every report view on Chromium and retain inspection screenshots."""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path("results").resolve()


def check():
    screenshots = ROOT / "screenshots"
    screenshots.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for label, width, height in [("desktop", 1440, 1000), ("mobile", 390, 844)]:
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto((ROOT / "reliability.html").as_uri())
            for view in ("calibration", "coverage", "countries", "confusion"):
                button = page.locator(f'button[data-view="{view}"]')
                button.click()
                assert button.get_attribute("aria-pressed") == "true"
                assert page.locator("#panel h2").is_visible()
                assert page.locator("#panel tbody tr").count() > 0
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (label, view, page.evaluate("document.documentElement.scrollWidth"))
                if view == "countries":
                    before = page.locator("#country-table tbody").inner_text()
                    page.select_option("#order", "difference")
                    gains = page.locator("#country-table tbody tr td:last-child").all_text_contents()
                    assert [float(x) for x in gains] == sorted(map(float, gains), reverse=True)
                    page.select_option("#order", "loss")
                    losses = page.locator("#country-table tbody tr td:last-child").all_text_contents()
                    assert [float(x) for x in losses] == sorted(map(float, losses))
                    page.select_option("#order", "country")
                    assert page.locator("#country-table tbody").inner_text() == before
                if view == "confusion":
                    page.select_option("#model", "prior")
                    prior = page.locator("#matrix tbody").inner_text()
                    page.select_option("#model", "logistic")
                    assert page.locator("#matrix tbody").inner_text() != prior
                page.screenshot(path=str(screenshots / f"{label}-{view}.png"), full_page=True)
                if label == "desktop":
                    page.screenshot(path=str(screenshots / f"{label}-{view}.jpg"), type="jpeg", quality=80, full_page=True)
            assert not errors, errors
            page.close()
        browser.close()


if __name__ == "__main__":
    check()
