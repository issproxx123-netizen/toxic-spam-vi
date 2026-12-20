import json, os, time
from playwright.sync_api import sync_playwright

PRODUCT_URLS = [
    "DÁN_LINK_SẢN_PHẨM_1",
    "DÁN_LINK_SẢN_PHẨM_2",
]
SCROLL_TIMES = 15
OUT_DIR = "data/raw/shop_json"
if any("DÁN_LINK" in u for u in PRODUCT_URLS):
    raise SystemExit("Hãy thay PRODUCT_URLS bằng link sản phẩm thật trước khi chạy.")
os.makedirs(OUT_DIR, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)   # hiện cửa sổ để bạn quan sát
    context = browser.new_context(locale="vi-VN")

    for i, url in enumerate(PRODUCT_URLS):
        captured = []

        def on_response(resp):
            u = resp.url.lower()
            if ("review" in u or "rating" in u) and "json" in resp.headers.get("content-type", ""):
                try:
                    captured.append({"url": resp.url, "data": resp.json()})
                except Exception:
                    pass

        page = context.new_page()
        page.on("response", on_response)
        print("Đang mở:", url)
        page.goto(url, wait_until="domcontentloaded")
        time.sleep(3)
        for _ in range(SCROLL_TIMES):
            page.mouse.wheel(0, 2500)
            time.sleep(2)
        page.close()

        with open(f"{OUT_DIR}/product_{i+1}.json", "w", encoding="utf-8") as f:
            json.dump(captured, f, ensure_ascii=False)
        print(f"  -> bắt được {len(captured)} phản hồi")
        time.sleep(5)

    browser.close()