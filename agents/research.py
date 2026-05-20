from __future__ import annotations

import json
import os
import re
from typing import Any

import requests
from bs4 import BeautifulSoup
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, stop_after_attempt, wait_exponential

from api.models import PipelineState, ProductInfo

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

JS_FIRST_DOMAINS = {"amazon.in", "amazon.com", "flipkart.com", "myntra.com", "meesho.com"}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
    "DNT": "1",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}

SYSTEM_PROMPT = """You are a product research specialist. Given raw text from an ecommerce product page (or just a URL),
extract the following information as a JSON object with these exact keys:
- title: product name (string) — infer from URL if not in text
- description: main product description (string, 2-3 sentences) — infer if needed
- features: list of key product features (list of strings, max 8) — infer from product type if needed
- pricing: price information (string) — use "Not available" if unknown
- reviews: list of up to 3 customer review snippets (list of strings) — use [] if none found
- brand_name: brand/company name (string) — infer from URL/title if needed
- brand_tone: tone/personality of the brand (e.g. "premium", "playful", "technical", "eco-conscious")
- target_audience: inferred target demographic (string)

IMPORTANT: Always return valid JSON even if the page content is minimal or blocked.
Use the product URL and any available text to make reasonable inferences.
Return ONLY valid JSON. No markdown fences, no extra text."""


def _extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "iframe"]):
        tag.decompose()
    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id=re.compile(r"product|detail|content|centerCol|ppd", re.I))
        or soup.find(class_=re.compile(r"product|detail|content|description", re.I))
        or soup.body
    )
    text = main.get_text(separator="\n", strip=True) if main else soup.get_text(separator="\n", strip=True)
    return text[:8000]


def _scrape_with_requests(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    return _extract_text(resp.text)


async def _scrape_with_playwright(url: str) -> str:
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-blink-features=AutomationControlled",
                "--disable-infobars",
            ],
        )
        context = await browser.new_context(
            user_agent=HEADERS["User-Agent"],
            locale="en-US",
            viewport={"width": 1280, "height": 800},
            extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
        )
        page = await context.new_page()
        await page.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
        )
        await page.goto(url, wait_until="domcontentloaded", timeout=45000)
        try:
            await page.wait_for_load_state("networkidle", timeout=10000)
        except Exception:
            pass
        html = await page.content()
        await browser.close()

    return _extract_text(html)


def _is_js_first(url: str) -> bool:
    for domain in JS_FIRST_DOMAINS:
        if domain in url:
            return True
    return False


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _call_groq(page_text: str, url: str) -> dict[str, Any]:
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY,
        temperature=0.2,
        max_tokens=1500,
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"Product URL: {url}\n\nPage content:\n{page_text or '(page content unavailable — infer from URL)'}\n\nExtract product info as JSON:"
        ),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


async def run_research_agent(state: PipelineState) -> PipelineState:
    url = state.url
    if not url:
        state.error = "No URL provided to research agent"
        return state

    page_text = ""

    if _is_js_first(url):
        try:
            page_text = await _scrape_with_playwright(url)
        except Exception as pw_err:
            print(f"[research] Playwright failed for {url}: {pw_err}")
            try:
                page_text = _scrape_with_requests(url)
            except Exception:
                pass
    else:
        try:
            page_text = _scrape_with_requests(url)
        except Exception:
            try:
                page_text = await _scrape_with_playwright(url)
            except Exception:
                pass

    try:
        data = _call_groq(page_text, url)
        state.product_info = ProductInfo(
            url=url,
            title=data.get("title", ""),
            description=data.get("description", ""),
            features=data.get("features", []),
            pricing=data.get("pricing", ""),
            reviews=data.get("reviews", []),
            brand_name=data.get("brand_name", ""),
            brand_tone=data.get("brand_tone", ""),
            target_audience=data.get("target_audience", ""),
            raw_html_snippet=page_text[:500],
        )
    except Exception as exc:
        state.error = f"Research agent LLM failed: {exc}"

    return state
