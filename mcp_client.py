import os
import json
from dotenv import load_dotenv
from mcp import StdioServerParameters

from mcpadapt.core import MCPAdapt
from mcpadapt.crewai_adapter import CrewAIAdapter

load_dotenv()

class MCPClient:
    def __init__(self):
        """Initialize Bright Data MCP client with REAL API zones."""
        self.server_params = StdioServerParameters(
            command="npx",
            args=["@brightdata/mcp"],
            env={
                "API_TOKEN": os.getenv("API_TOKEN"),
                "WEB_UNLOCKER_ZONE": os.getenv("WEB_UNLOCKER_ZONE"),
                "BROWSER_ZONE": os.getenv("BROWSER_ZONE"),
                "SEARCH_ENGINE_ZONE": os.getenv("SEARCH_ENGINE_ZONE"),  # IMPORTANT
            }
        )

        # Zone names
        self.unlocker_zone = os.getenv("WEB_UNLOCKER_ZONE")
        self.browser_zone = os.getenv("BROWSER_ZONE")
        self.serp_zone = os.getenv("SEARCH_ENGINE_ZONE")

        print("✅ BrightData MCP client initialized")

    # --------------------------------------------------------------------
    # 🔍 1. HIGH-LEVEL SEARCH HELPERS USING MCP
    # --------------------------------------------------------------------
    def search_company_news(self, company_name):
        query = f"{company_name} news press release hiring expansion"
        results = self._mcp_search(query)
        return {
            "query": query,
            "results": results.get("results", [])[:5],
            "source": "brightdata_mcp"
        }

    def search_funding_news(self, company_name):
        query = f"{company_name} funding investment raised Series seed"
        results = self._mcp_search(query)
        return {
            "query": query,
            "results": self._filter_funding_results(results.get("results", [])),
            "source": "brightdata_mcp"
        }

    def scrape_company_website(self, domain):
        if not domain:
            return {"error": "No domain provided"}

        query = f"site:{domain} about company technology"
        raw = self._mcp_search(query)

        if not raw.get("results"):
            return {"error": "No website data found", "source": "brightdata_mcp"}

        return self._parse_website_results(raw["results"], f"https://{domain}")

    def scrape_company_linkedin(self, company_name):
        query = f"{company_name} LinkedIn hiring jobs careers"
        raw = self._mcp_search(query)

        if not raw.get("results"):
            return {"error": "No LinkedIn data found", "source": "brightdata_mcp"}

        linkedin_url = (
            "https://linkedin.com/company/"
            + company_name.lower().replace(" ", "-").strip("-")
        )

        return self._parse_linkedin_search_results(raw["results"], linkedin_url)

    # --------------------------------------------------------------------
    # 🔥 2. CORE MCP SEARCH LOGIC — NOW USES REAL SERP API
    # --------------------------------------------------------------------
    def _mcp_search(self, query, num_results=10):
        """Perform MCP search using SERP API FIRST, then other tools."""
        with MCPAdapt(self.server_params, CrewAIAdapter()) as mcp_tools:
            try:
                if not mcp_tools:
                    print("⚠️ No MCP tools available")
                    return {"results": []}

                for tool in mcp_tools:
                    tool_name = getattr(tool, "name", "").lower()
                    print(f"🔍 MCP Tool Found: {tool_name}")

                    # ----------------------------------------------------------
                    # 🟦 PRIORITY 1 — REAL SERP API
                    # ----------------------------------------------------------
                    if "serp" in tool_name or "search_engine_zone" in tool_name:
                        print(f"🟦 Using SERP API: {tool_name}")
                        try:
                            result = tool._run(
                                query=query,
                                zone=self.serp_zone
                            )
                            return self._parse_mcp_results(result)
                        except Exception as e:
                            print(f"❌ SERP API failed: {e}")
                            continue

                    # ----------------------------------------------------------
                    # 🟨 PRIORITY 2 — search_engine (BUT STILL MCP, NOT REGEX)
                    # ----------------------------------------------------------
                    if "search_engine" in tool_name and "batch" not in tool_name:
                        print(f"🟨 Using search_engine: {tool_name}")
                        try:
                            result = tool._run(
                                query=query,
                                engine="google"
                            )
                            return self._parse_mcp_results(result)
                        except Exception as e:
                            print(f"❌ search_engine failed: {e}")
                            continue

                print(f"⚠️ No MCP tool matched query: {query}")
                return {"results": []}

            except Exception as e:
                print(f"❌ MCP search failed: {e}")
                return {"results": []}

    # --------------------------------------------------------------------
    # 3. POST-PROCESSING / PARSING
    # --------------------------------------------------------------------
    def _parse_mcp_results(self, result):
        """Normalize MCP results format."""
        try:
            if isinstance(result, dict) and "results" in result:
                print(f"🔹 MCP returned {len(result['results'])} results")
                return result

            if isinstance(result, list):
                print(f"🔹 MCP returned list {len(result)}")
                return {"results": result}

            if isinstance(result, str):
                try:
                    parsed = json.loads(result)
                    if isinstance(parsed, dict):
                        return parsed
                except:
                    print("⚠️ MCP returned raw string, ignoring")
                    return {"results": []}

            print("⚠️ Unexpected MCP format")
            return {"results": []}

        except Exception:
            return {"results": []}

    # --------------------------------------------------------------------
    # 4. WEBSITE PARSING
    # --------------------------------------------------------------------
    def _parse_website_results(self, results, url):
        title = ""
        description = ""
        technologies = []

        for r in results:
            if not title:
                title = r.get("title", "")
            if not description:
                description = r.get("snippet", "")

            content = (r.get("title", "") + " " + r.get("snippet", "")).lower()

            tech_map = {
                "react": "React",
                "angular": "Angular",
                "vue": "Vue.js",
                "node": "Node.js",
                "python": "Python",
                "aws": "AWS",
                "gcp": "GCP",
                "azure": "Azure",
            }

            for key, tech in tech_map.items():
                if key in content and tech not in technologies:
                    technologies.append(tech)

        return {
            "url": url,
            "title": title,
            "description": description,
            "technologies": technologies,
            "source": "brightdata_mcp",
        }

    # --------------------------------------------------------------------
    # 5. LINKEDIN PARSING
    # --------------------------------------------------------------------
    def _parse_linkedin_search_results(self, results, linkedin_url):
        hiring_posts = []
        updates = []

        for r in results:
            title = r.get("title", "").lower()
            snippet = r.get("snippet", "").lower()

            if any(k in title for k in ["hiring", "career", "jobs"]):
                hiring_posts.append({
                    "title": r.get("title", ""),
                    "source": "linkedin_mcp"
                })

            if any(k in snippet for k in ["announces", "launch"]):
                updates.append({
                    "type": "company_update",
                    "content": snippet[:200]
                })

        return {
            "url": linkedin_url,
            "hiring_posts": hiring_posts,
            "recent_activity": updates,
            "employee_count": None,
            "source": "brightdata_mcp"
        }

    # --------------------------------------------------------------------
    # 6. FUNDING FILTER
    # --------------------------------------------------------------------
    def _filter_funding_results(self, results):
        keywords = ["funding", "investment", "series", "seed", "raises"]

        filtered = []
        for r in results:
            text = (r.get("title", "") + " " + r.get("snippet", "")).lower()

            if any(k in text for k in keywords):
                filtered.append({
                    "title": r.get("title", ""),
                    "url": r.get("url", "")
                })

        return filtered
