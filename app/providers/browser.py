"""Headless-browser page reader for chat (Playwright). Real pages only; SSRF-guarded; output is untrusted."""
import asyncio
import ipaddress
import re
import socket
from urllib.parse import urlparse

URL_RE = re.compile(r"https?://[^\s<>\")\]]+")
MAX_CHARS = 9000
_sem = asyncio.Semaphore(2)


class BrowseError(Exception):
    pass


def _public(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    return bool(infos) and all(ipaddress.ip_address(i[4][0]).is_global for i in infos)


def check_url(url: str) -> None:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise BrowseError("Only http(s) URLs can be opened.")
    if not _public(p.hostname):
        raise BrowseError("Blocked: address is private, local or unresolvable.")


async def read_page(url: str, timeout_s: int = 20) -> dict:
    """-> {url, title, text}. Raises BrowseError."""
    check_url(url)
    from playwright.async_api import async_playwright, Error as PWError
    async with _sem, async_playwright() as pw:
        try:
            browser = await pw.chromium.launch(headless=True)
        except PWError:
            raise BrowseError("Browser engine missing. Run: playwright install chromium")
        try:
            ctx = await browser.new_context(java_script_enabled=True, accept_downloads=False,
                                            user_agent="Mozilla/5.0 (compatible; SyntraBrowse/1.0)")
            page = await ctx.new_page()

            async def guard(route):
                req = route.request
                h = urlparse(req.url).hostname or ""
                if req.resource_type in ("image", "media", "font") or not await asyncio.to_thread(_public, h):
                    await route.abort()
                else:
                    await route.continue_()
            await page.route("**/*", guard)
            try:
                resp = await page.goto(url, timeout=timeout_s * 1000, wait_until="domcontentloaded")
                await page.wait_for_timeout(1200)
            except PWError as e:
                raise BrowseError(f"Could not load page: {str(e).splitlines()[0][:120]}")
            if resp and resp.status >= 400:
                raise BrowseError(f"Page returned HTTP {resp.status}.")
            title = (await page.title()) or url
            text = await page.evaluate("""() => { for (const s of document.querySelectorAll('script,style,nav,footer,header,aside,noscript,form')) s.remove();
                const m = document.querySelector('article,main') || document.body; return m ? m.innerText : ''; }""")
            text = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()
            if len(text) < 40:
                raise BrowseError("Page had no readable text.")
            return {"url": page.url, "title": title.strip()[:200], "text": text[:MAX_CHARS]}
        finally:
            await browser.close()
