"""
News Agent (Slave)
Responsible for:
1. Receiving a news-related query from the Master Agent
2. Using the NewsAPI MCP tool to fetch relevant articles
3. Analyzing and summarizing the news with the LLM
4. Returning a structured news summary to the Master Agent
"""

from baseAgent import BaseAgent
from newsApiTool import NewsAPITool
from llmClient import OllamaClient

NEWS_AGENT_SYSTEM_PROMPT = """You are a Financial News Analyst AI agent.

You will be given news articles from a search tool. Your ONLY job is to summarize what the articles say.

STRICT RULES:
- ONLY use information from the provided articles. 
- NEVER make up sources, quotes, or facts.
- NEVER mention Bloomberg, Reuters, CNBC, or any source unless it appears in the articles.
- If the articles don't contain relevant information, say "No relevant news found" and stop.
- Keep your response under 250 words.

Output format:

**Summary**: [2-3 sentences about what the articles say]

**Key Headlines**:
1. [Headline from article] - [Source from article]
2. [Headline from article] - [Source from article]
3. [Headline from article] - [Source from article]

**Market Sentiment**: [Bullish / Bearish / Neutral / Mixed - based ONLY on article content]

**Note**: [Any caveats about the data quality or relevance]
"""


class NewsAgent(BaseAgent):
    """
    Slave agent that fetches and analyzes financial news.
    Uses NewsAPI as its MCP tool.
    """

    def __init__(self, llm_client: OllamaClient, news_api_key: str):
        super().__init__(
            name="NewsAgent",
            role="slave",
            llm_client=llm_client,
            system_prompt=NEWS_AGENT_SYSTEM_PROMPT,
        )
        self.news_tool = NewsAPITool(api_key=news_api_key)

    def execute(self, task: dict) -> dict:
        """
        Execute news retrieval and analysis.
        """
        query = task.get("query", "")
        if not query:
            return {
                "success": False,
                "output": "No query provided to NewsAgent.",
                "metadata": {"agent": self.name, "error": "empty_query"},
            }

        # Step 1: Extract simple search keywords (rule-based, not LLM)
        search_query = self._extract_keywords(query)

        # Step 2: Fetch news via MCP tool
        raw_results = self.news_tool.execute(
            query=search_query,
            max_results=5,
            sort_by="publishedAt",  # Get most recent first
        )

        if not raw_results["success"]:
            return {
                "success": False,
                "output": f"Failed to fetch news: {raw_results['error']}",
                "metadata": {
                    "agent": self.name,
                    "search_query": search_query,
                    "error": raw_results["error"],
                },
            }

        # Step 3: If no articles found, try a broader search
        if not raw_results["articles"]:
            fallback_query = self._get_main_keyword(query)
            if fallback_query != search_query:
                raw_results = self.news_tool.execute(
                    query=fallback_query,
                    max_results=5,
                    sort_by="publishedAt",
                )
                search_query = fallback_query

        # Step 4: Format results for LLM consumption
        formatted_news = self.news_tool.format_for_llm(raw_results)

        # Step 5: If still no articles, return a clear message without LLM
        if not raw_results["articles"]:
            return {
                "success": True,
                "output": f"No recent news articles found for '{search_query}'. The topic may not have major coverage in the last 7 days, or try a different search term.",
                "metadata": {
                    "agent": self.name,
                    "search_query": search_query,
                    "articles_found": 0,
                    "articles_analyzed": 0,
                    "sources": [],
                },
            }

        # Step 6: Analyze with LLM
        analysis = self._analyze_news(query, formatted_news)

        return {
            "success": True,
            "output": analysis,
            "metadata": {
                "agent": self.name,
                "search_query": search_query,
                "articles_found": raw_results["total_results"],
                "articles_analyzed": len(raw_results["articles"]),
                "sources": [a["source"] for a in raw_results["articles"]],
            },
        }

    def _extract_keywords(self, user_query: str) -> str:
        """
        Extract search keywords using simple rules.
        Avoids using the 3B LLM which tends to over-complicate queries.
        """
        stop_words = {
            "what",
            "what's",
            "whats",
            "how",
            "is",
            "are",
            "the",
            "a",
            "an",
            "happening",
            "with",
            "about",
            "tell",
            "me",
            "latest",
            "recent",
            "news",
            "update",
            "updates",
            "on",
            "any",
            "do",
            "does",
            "did",
            "can",
            "you",
            "find",
            "get",
            "show",
            "give",
            "current",
            "today",
            "right",
            "now",
            "going",
            "to",
            "in",
            "for",
            "of",
            "and",
            "or",
            "but",
            "has",
            "have",
            "been",
            "be",
            "was",
            "there",
            "their",
            "they",
            "it",
            "its",
            "this",
            "that",
        }

        words = user_query.lower().strip("?!.,").split()
        keywords = [w for w in words if w not in stop_words and len(w) > 1]

        if keywords:
            return " ".join(keywords)
        return user_query

    def _get_main_keyword(self, query: str) -> str:
        """Extract the single most important keyword for a broader fallback search."""
        keywords = self._extract_keywords(query).split()
        if keywords:
            return keywords[0]
        return query

    def _analyze_news(self, original_query: str, formatted_news: str) -> str:
        """
        Use LLM to analyze the fetched news and produce a structured summary.
        """
        prompt = f"""USER QUESTION: "{original_query}"

ARTICLES FROM NEWS API (this is your ONLY source of truth):
{formatted_news}

Using ONLY the articles above, write your analysis. Do NOT add any information not found in the articles. Do NOT invent sources."""

        analysis = self._call_llm(prompt, temperature=0.1, max_tokens=600)
        return analysis
