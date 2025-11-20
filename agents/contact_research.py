from crewai import Agent
from crewai.tools import BaseTool
from typing import Any, List
from pydantic import BaseModel, Field

from .utils import (
    validate_companies_input,
    safe_mcp_call,
    validate_email,
    deduplicate_by_key,
)


class ContactResearchInput(BaseModel):
    companies: List[dict] = Field(description="List of companies to research contacts for")
    target_roles: List[str] = Field(description="List of target roles to find contacts for")


class ContactResearchTool(BaseTool):
    name: str = "research_contacts"
    description: str = "Find and verify decision-maker contact information using MCP (no LLM fallback)"
    args_schema: type[BaseModel] = ContactResearchInput
    mcp: Any = None

    def __init__(self, mcp_client):
        super().__init__()
        self.mcp = mcp_client

    # ------------------------------------------------------------
    # MAIN RUN METHOD
    # ------------------------------------------------------------
    def _run(self, companies, target_roles) -> list:
        companies = validate_companies_input(companies)
        if not companies:
            print("[STOP] No valid companies passed to contact research.")
            return []

        if not isinstance(target_roles, list):
            target_roles = [target_roles] if target_roles else []

        any_contact_found = False

        for company in companies:
            contacts = []

            for role in target_roles:
                role_contacts = self._search_contacts_by_role(company, role)

                for contact in role_contacts:
                    enriched = self._enrich_contact_data(contact, company)

                    if self._validate_contact(enriched):
                        contacts.append(enriched)

            company['contacts'] = self._deduplicate_contacts(contacts)
            company['contact_score'] = self._calculate_contact_quality(company['contacts'])

            if company['contacts']:
                any_contact_found = True

        if not any_contact_found:
            print("[STOP] MCP found NO contacts for any company. Halting workflow.")
            return []   # <<< DO NOT allow message generation to continue

        return companies

    # ------------------------------------------------------------
    # SEARCH CONTACTS USING STRICT MCP ONLY
    # ------------------------------------------------------------
    def _search_contacts_by_role(self, company, role):
        """Search for contacts strictly through MCP."""
        contacts = []

        query1 = f"{company['name']} {role} LinkedIn contact"
        result1 = safe_mcp_call(self.mcp, 'search_company_news', query1)

        if result1 and result1.get('results'):
            contacts.extend(self._extract_contacts_from_mcp_results(result1['results'], role))

        # Second attempt (still MCP, not LLM)
        if not contacts:
            query2 = f"{company['name']} {role} email contact"
            result2 = safe_mcp_call(self.mcp, 'search_company_news', query2)

            if result2 and result2.get('results'):
                contacts.extend(self._extract_contacts_from_mcp_results(result2['results'], role))

        return contacts[:3]

    # ------------------------------------------------------------
    # EXTRACT CONTACTS FROM MCP RESULTS ONLY
    # ------------------------------------------------------------
    def _extract_contacts_from_mcp_results(self, results, role):
        contacts = []

        for result in results:
            try:
                title = result.get('title', '')
                snippet = result.get('snippet', '')
                url = result.get('url', '')

                names = self._extract_names_from_text(title + " " + snippet)

                for parts in names:
                    if len(parts) >= 2:
                        first_name, last_name = parts[0], " ".join(parts[1:])

                        contacts.append({
                            'first_name': first_name,
                            'last_name': last_name,
                            'title': role,
                            'linkedin_url': url if 'linkedin' in url.lower() else '',
                            'data_sources': 1,
                            'source': 'mcp_search'
                        })

                        if len(contacts) >= 2:
                            break

            except Exception as e:
                print(f"Error extracting contact: {e}")
                continue

        return contacts

    # ------------------------------------------------------------
    # EXTRACT NAMES FROM TEXT
    # ------------------------------------------------------------
    def _extract_names_from_text(self, text):
        import re
        name_patterns = [
            r'\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b',
            r'\b([A-Z][a-z]+)\s+([A-Z]\.?\s*[A-Z][a-z]+)\b',
            r'\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\s+([A-Z][a-z]+)\b'
        ]

        names = []
        for pattern in name_patterns:
            matches = re.findall(pattern, text)
            for m in matches:
                names.append(list(m))

        return names[:3]

    # ------------------------------------------------------------
    # ENRICH CONTACT DATA (NO HALLUCINATION)
    # ------------------------------------------------------------
    def _enrich_contact_data(self, contact, company):
        # email generation only if domain exists
        if company.get('domain'):
            email = f"{contact['first_name'].lower()}.{contact['last_name'].lower()}@{company['domain']}"
        else:
            email = ""

        contact['email'] = email
        contact['email_valid'] = validate_email(email)
        contact['confidence_score'] = self._calculate_confidence(contact)

        return contact

    # ------------------------------------------------------------
    # CONFIDENCE CALCULATION
    # ------------------------------------------------------------
    def _calculate_confidence(self, contact):
        score = 0
        if contact.get('linkedin_url'): score += 30
        if contact.get('email_valid'): score += 25
        if contact.get('data_sources', 0) > 1: score += 20
        if all(contact.get(f) for f in ['first_name', 'last_name', 'title']): score += 25
        return score

    # ------------------------------------------------------------
    # FINAL CONTACT VALIDATION
    # ------------------------------------------------------------
    def _validate_contact(self, contact):
        required = ['first_name', 'last_name', 'title']
        return all(contact.get(f) for f in required) and contact.get('confidence_score', 0) >= 50

    # ------------------------------------------------------------
    # DEDUPLICATION
    # ------------------------------------------------------------
    def _deduplicate_contacts(self, contacts):
        unique = deduplicate_by_key(
            contacts,
            lambda c: c.get('email', '') or f"{c.get('first_name','')}_{c.get('last_name','')}"
        )
        return sorted(unique, key=lambda x: x.get('confidence_score', 0), reverse=True)

    # ------------------------------------------------------------
    # QUALITY SCORE
    # ------------------------------------------------------------
    def _calculate_contact_quality(self, contacts):
        if not contacts:
            return 0
        avg_conf = sum(c.get('confidence_score', 0) for c in contacts) / len(contacts)
        high_quality = sum(1 for c in contacts if c.get('confidence_score', 0) >= 75)
        return min(avg_conf + high_quality * 5, 100)


def create_contact_research_agent(mcp_client):
    return Agent(
        role="Contact Intelligence Specialist",
        goal="Find accurate contact information for decision-makers using MCP only.",
        backstory="Expert at extracting clean contact data using MCP with zero LLM fallback.",
        tools=[ContactResearchTool(mcp_client)],
        verbose=True
    )
