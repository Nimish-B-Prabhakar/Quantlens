"""
News MCP Server
Wraps NewsAPI.org as a tool interface that the News Agent can call.
"""

import httpx
from typing import Optional
from datetime import datetime, timedelta


class NewsAPITool:
    """
    MCP-style tool that interfaces with NewsAPI.org.
    """

    TOOL_NAME = "search_news"
    TOOL_DESCRIPTION = "Search for recent news articles on a given topic."

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://newsapi.org/v2"

    def execute(
        self,
        query: str,
        category: Optional[str] = None,
        max_results: int = 5,
        sort_by: str = "publishedAt",
    ) -> dict:
        """
        Execute the news search tool and return structured results.
        """
        max_results = min(max(1, max_results), 10)

        try:
            # Use /everything endpoint for query-based search
            params = {
                "q": query,
                "apiKey": self.api_key,
                "pageSize": max_results,
                "sortBy": sort_by,
                "language": "en",
                # Search last 14 days for better coverage
                "from": (datetime.now() - timedelta(days=14)).strftime("%Y-%m-%d"),
            }

            with httpx.Client(timeout=15.0) as client:
                response = client.get(
                    f"{self.base_url}/everything",
                    params=params,
                )

                if response.status_code == 401:
                    return {
                        "success": False,
                        "articles": [],
                        "total_results": 0,
                        "error": "Invalid API key. Check your NEWSAPI_KEY in .env",
                    }

                if response.status_code == 429:
                    return {
                        "success": False,
                        "articles": [],
                        "total_results": 0,
                        "error": "Rate limit exceeded. Free tier allows 100 requests/day.",
                    }

                response.raise_for_status()
                data = response.json()

            if data.get("status") != "ok":
                return {
                    "success": False,
                    "articles": [],
                    "total_results": 0,
                    "error": data.get("message", "Unknown NewsAPI error"),
                }

            articles = []
            for article in data.get("articles", [])[:max_results]:
                # Skip removed/empty articles
                title = article.get("title", "")
                if not title or title == "[Removed]":
                    continue

                articles.append(
                    {
                        "title": title,
                        "description": article.get("description") or "No description",
                        "source": article.get("source", {}).get("name", "Unknown"),
                        "published_at": article.get("publishedAt", "Unknown"),
                        "url": article.get("url", ""),
                        "content_snippet": (article.get("content") or "")[:300],
                    }
                )

            return {
                "success": True,
                "articles": articles,
                "total_results": data.get("totalResults", 0),
                "query_used": query,
                "error": None,
            }

        except httpx.ConnectError:
            return {
                "success": False,
                "articles": [],
                "total_results": 0,
                "error": "Cannot connect to NewsAPI.org. Check your internet connection.",
            }
        except Exception as e:
            return {
                "success": False,
                "articles": [],
                "total_results": 0,
                "error": f"Unexpected error: {str(e)}",
            }

    def format_for_llm(self, results: dict) -> str:
        """
        Format the raw API results into clean text for the LLM.
        """
        if not results["success"]:
            return f"NEWS SEARCH FAILED: {results['error']}"

        if not results["articles"]:
            return f"No news articles found for query: '{results['query_used']}'"

        lines = [
            f"SEARCH QUERY: '{results['query_used']}'",
            f"ARTICLES FOUND: {len(results['articles'])}",
            "",
        ]

        for i, article in enumerate(results["articles"], 1):
            lines.append(f"ARTICLE {i}:")
            lines.append(f"  Title: {article['title']}")
            lines.append(f"  Source: {article['source']}")
            lines.append(f"  Date: {article['published_at']}")
            lines.append(f"  Description: {article['description']}")
            if article["content_snippet"]:
                lines.append(f"  Content: {article['content_snippet']}")
            lines.append("")

        return "\n".join(lines)
