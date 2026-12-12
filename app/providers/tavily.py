import httpx


class SearchError(Exception):
    pass


async def search(api_key: str, query: str, max_results: int = 5, depth: str = "basic") -> list[dict]:
    async with httpx.AsyncClient(timeout=30) as c:
        try:
            r = await c.post("https://api.tavily.com/search",
                             headers={"Authorization": f"Bearer {api_key}"},
                             json={"query": query, "max_results": max_results, "search_depth": depth})
        except httpx.HTTPError as e:
            raise SearchError(f"Tavily unreachable: {type(e).__name__}")
    if r.status_code in (401, 403):
        raise SearchError("Tavily API key invalid.")
    if r.status_code == 429:
        raise SearchError("Tavily rate/credit limit reached.")
    if r.status_code >= 400:
        raise SearchError(f"Tavily error HTTP {r.status_code}.")
    return [{"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("content", ""),
             "score": x.get("score")} for x in r.json().get("results", [])]
