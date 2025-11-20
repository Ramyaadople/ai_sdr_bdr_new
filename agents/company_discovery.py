from crewai import Agent, Task
from crewai.tools import BaseTool
from typing import Any, List
from pydantic import BaseModel, Field

from .utils import (
    validate_companies_input,
    safe_mcp_call,
    deduplicate_by_key,
    extract_domain_from_url,
)


class CompanyDiscoveryInput(BaseModel):
    industry: str = Field(description="Target industry for company discovery")
    size_range: str = Field(description="Company size range (startup, small, medium, enterprise)")
    location: str = Field(default="", description="Geographic location or region")


class CompanyDiscoveryTool(BaseTool):
    name: str = "discover_companies"
    description: str = "Find companies matching ICP criteria using MCP (no LLM fallback)"
    args_schema: type[BaseModel] = CompanyDiscoveryInput
    mcp: Any = None

    def __init__(self, mcp_client):
        super().__init__()
        self.mcp = mcp_client

    def _run(self, industry: str, size_range: str, location: str = "") -> list:
        companies = []

        search_terms = [
            f"{industry} companies {size_range}",
            f"{industry} startups {location}".strip(),
            f"{industry} technology companies",
        ]

        for term in search_terms:
            results = self._search_companies(term)
            for company in results:
                enriched = self._enrich_company_data(company)
                if self._matches_icp(enriched, industry, size_range):
                    companies.append(enriched)

        final_companies = deduplicate_by_key(companies, lambda c: (c.get('domain') or c.get('name', '')).lower())

        if not final_companies:
            print("[STOP] No companies found using MCP. Halting workflow at discovery stage.")
            return []

        return final_companies

    def _search_companies(self, term):
        """Search for companies using MCP — returns list of basic company dicts or []"""
        try:
            companies = []

            search_queries = [
                f"{term} directory",
                f"{term} list",
                f"{term} news",
            ]

            for query in search_queries:
                try:
                    results = self._perform_company_search(query)
                    companies.extend(results)

                    if len(companies) >= 10:
                        break

                except Exception as e:
                    print(f"Error in search query '{query}': {str(e)}")
                    continue

            return self._filter_unique_companies(companies)

        except Exception as e:
            print(f"Error searching companies for '{term}': {str(e)}")
            return []

    def _enrich_company_data(self, company):
        """Enrich company data using MCP scrapers. If MCP returns no data, keep fields empty."""
        linkedin_data = {}
        website_data = {}

        if self.mcp:
            linkedin_data = safe_mcp_call(self.mcp, 'scrape_company_linkedin', company.get('name', '')) or {}
            website_data = safe_mcp_call(self.mcp, 'scrape_company_website', company.get('domain', '')) or {}

        # Do NOT invent or default values that could be hallucinated
        employee_count = linkedin_data.get('employee_count')
        if employee_count is None:
            employee_count = 0

        enriched = {
            **company,
            'linkedin_intelligence': linkedin_data,
            'website_intelligence': website_data,
            'employee_count': employee_count,
            'icp_score': 0,
        }

        # attempt to set domain if missing using extracted url from website intelligence
        if not enriched.get('domain'):
            possible_url = website_data.get('url') or website_data.get('homepage') or company.get('url', '')
            enriched['domain'] = extract_domain_from_url(possible_url)

        return enriched

    def _matches_icp(self, company, industry, size_range):
        score = 0
        if industry and industry.lower() in (company.get('industry') or '').lower():
            score += 30
        if self._check_size_range(company.get('employee_count', 0), size_range):
            score += 25

        if company.get('name') and company.get('domain'):
            score += 20

        company['icp_score'] = score

        return score >= 20

    def _check_size_range(self, count, size_range):
        ranges = {'startup': (1, 50), 'small': (51, 200), 'medium': (201, 1000)}
        min_size, max_size = ranges.get(size_range, (0, 999999))
        return min_size <= count <= max_size

    def _perform_company_search(self, query):
        """Perform company search using MCP."""
        search_result = safe_mcp_call(self.mcp, 'search_company_news', query)

        if search_result and isinstance(search_result, dict) and search_result.get('results'):
            return self._extract_companies_from_mcp_results(search_result['results'], query)
        else:
            print(f"[MCP] No MCP results for: {query}")
            return []

    def _filter_unique_companies(self, companies):
        """Filter out duplicate companies (by name)."""
        seen_names = set()
        unique_companies = []

        for company in companies:
            name_key = (company.get('name') or '').strip().lower()
            if name_key and name_key not in seen_names:
                seen_names.add(name_key)
                unique_companies.append(company)

        return unique_companies

    def _extract_companies_from_mcp_results(self, mcp_results, original_query):
        """Extract company information from MCP search results."""
        companies = []

        for result in mcp_results[:10]:
            try:
                title = result.get('title', '') or ''
                url = result.get('url', '') or ''
                snippet = result.get('snippet', '') or ''

                company_name = self._extract_company_name_from_result(title, url)

                if company_name and len(company_name) > 2:
                    domain = self._extract_domain_from_url(url) or extract_domain_from_url(url)

                    industry = self._extract_industry_from_query(original_query)

                    companies.append({
                        'name': company_name,
                        'domain': domain,
                        'industry': industry,
                        'source_url': url,
                        'snippet': snippet,
                    })

            except Exception as e:
                print(f"Error extracting company from MCP result: {str(e)}")
                continue

        return companies

    def _extract_company_name_from_result(self, title, url):
        """Extract company name from search result title or URL."""
        import re

        if title:
            title_clean = re.sub(r'[\|\-\—\–].*$', '', title).strip()
            title_clean = re.sub(r'\s+(Inc|Corp|LLC|Ltd|Solutions|Systems|Technologies|Software|Platform|Company)$', '', title_clean, flags=re.IGNORECASE)
            if 2 < len(title_clean) < 100:
                return title_clean

        if url:
            try:
                domain_parts = url.split('/')[2].split('.')
                if len(domain_parts) > 1:
                    return domain_parts[0].title()
            except Exception:
                pass

        return None

    def _extract_domain_from_url(self, url):
        """Extract domain from URL (simple fallback)."""
        return extract_domain_from_url(url)

    def _extract_industry_from_query(self, query):
        """Extract industry from search query."""
        query_lower = (query or '').lower()

        industry_mappings = {
            'saas': 'SaaS',
            'fintech': 'FinTech',
            'ecommerce': 'E-commerce',
            'healthcare': 'Healthcare',
            'ai': 'AI/ML',
            'machine learning': 'AI/ML',
            'artificial intelligence': 'AI/ML'
        }

        for keyword, industry in industry_mappings.items():
            if keyword in query_lower:
                return industry

        return 'Technology'


def create_company_discovery_agent(mcp_client):
    return Agent(
        role='Company Discovery Specialist',
        goal='Find high-quality prospects matching ICP criteria',
        backstory='Expert at identifying potential customers using real-time MCP intelligence.',
        tools=[CompanyDiscoveryTool(mcp_client)],
        verbose=True
    )
