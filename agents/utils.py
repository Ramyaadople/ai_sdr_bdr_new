"""
Shared utility functions for all agent modules.
"""
from typing import List, Dict, Any, Callable
import re


def validate_companies_input(companies: Any) -> List[Dict]:
    """Validate and normalize companies input across all agents."""
    if isinstance(companies, dict) and 'companies' in companies:
        companies = companies['companies']
    
    if not isinstance(companies, list):
        print(f"Warning: Expected list of companies, got {type(companies)}")
        return []
    
    if not companies:
        print("No companies provided")
        return []
    
    valid_companies = []
    for company in companies:
        if isinstance(company, dict):
            valid_companies.append(company)
        else:
            print(f"Warning: Expected company dict, got {type(company)}")
    
    return valid_companies


def safe_mcp_call(mcp_client: Any, method_name: str, *args, **kwargs) -> Dict:
    """
    Call MCP safely. If MCP fails or returns no usable data, return an empty dict.
    IMPORTANT: This function MUST NOT fallback to any LLM or other data source.
    """
    try:
        method = getattr(mcp_client, method_name)
    except Exception as e:
        print(f"[MCP ERROR] MCP client has no method '{method_name}': {e}")
        return {}

    try:
        result = method(*args, **kwargs)
    except Exception as e:
        print(f"[MCP ERROR] Failed to call {method_name}: {e}")
        return {}

    # Treat empty responses or explicit error keys as "no data"
    if not result:
        print(f"[MCP] No data returned from {method_name}")
        return {}

    if isinstance(result, dict) and result.get("error"):
        print(f"[MCP] Error in response from {method_name}: {result.get('error')}")
        return {}

    return result


def validate_email(email: str) -> bool:
    """Validate email format."""
    if not email or not isinstance(email, str):
        return False
    pattern = r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def deduplicate_by_key(items: List[Dict], key_func: Callable[[Dict], Any]) -> List[Dict]:
    """Remove duplicates from list of dicts using a key function."""
    seen = set()
    unique_items = []
    
    for item in items:
        try:
            key = key_func(item)
        except Exception:
            key = None
        if key and key not in seen:
            seen.add(key)
            unique_items.append(item)
    
    return unique_items


def extract_domain_from_url(url: str) -> str:
    """Extract domain from URL with fallback parsing."""
    if not url or not isinstance(url, str):
        return ""
    
    try:
        from urllib.parse import urlparse
        parsed = urlparse(url.strip())
        netloc = parsed.netloc or parsed.path  # sometimes urlparse puts domain in path if schema missing
        # remove port if present
        domain = netloc.split(':')[0]
        # strip leading 'www.'
        if domain.startswith('www.'):
            domain = domain[4:]
        return domain.lower()
    except Exception:
        try:
            if '//' in url:
                domain = url.split('//', 1)[1].split('/')[0].split(':')[0]
                if domain.startswith('www.'):
                    domain = domain[4:]
                return domain.lower()
            return url.split('/')[0].split(':')[0].lower()
        except Exception:
            return ""
