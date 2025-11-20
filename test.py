import os
import json
from agents.company_discovery import create_company_discovery_agent
from agents.contact_research import create_contact_research_agent
from agents.message_generation import create_message_generation_agent
from mcp_client import MCPClient

INDUSTRY = "AI"
SIZE_RANGE = "startup"
LOCATION = "USA"

MAX_TEST_COMPANIES = 1


def pretty(title, data):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(json.dumps(data, indent=4))
    print()


def verify_env():
    print("\n=== CHECKING BRIGHT DATA API TOKEN ===")

    api1 = os.getenv("BRIGHTDATA_API_TOKEN")
    api2 = os.getenv("API_TOKEN")

    if api1:
        print("✔ BRIGHTDATA_API_TOKEN found")
        return api1

    if api2:
        print("✔ API_TOKEN found")
        return api2

    print("\n❌ No API token found!")
    print("➡ Please run:  export API_TOKEN=YOUR_KEY\n")
    return None


def main():
    print("\n=== INITIALIZING MCP CLIENT ===\n")

    token = verify_env()
    if not token:
        print("🚫 Cannot continue without BrightData API token.")
        return

    # Initialize client
    mcp = MCPClient()

    # ============================================================
    # STEP 1 → COMPANY DISCOVERY (MCP ONLY)
    # ============================================================
    print("\n=== RUNNING COMPANY DISCOVERY ===\n")

    discovery_agent = create_company_discovery_agent(mcp)
    discovery_tool = discovery_agent.tools[0]

    try:
        companies = discovery_tool._run(
            industry=INDUSTRY,
            size_range=SIZE_RANGE,
            location=LOCATION
        )
    except Exception as e:
        print(f"\n❌ Company discovery error: {str(e)}")
        return

    pretty("MCP Company Discovery Results", companies)

    if not companies or isinstance(companies, dict) and companies.get("error"):
        print("\n⚠ No companies returned from MCP.\nStopping workflow.")
        return

    companies = companies[:MAX_TEST_COMPANIES]

    # ============================================================
    # STEP 2 → CONTACT RESEARCH (MCP ONLY)
    # ============================================================
    print("\n=== RUNNING CONTACT RESEARCH ===\n")

    contact_agent = create_contact_research_agent(mcp)
    contact_tool = contact_agent.tools[0]

    try:
        companies_with_contacts = contact_tool._run(
            companies=companies,
            target_roles=["CEO", "CTO", "Founder", "Head of Engineering"]
        )
    except Exception as e:
        print(f"\n❌ Contact research error: {str(e)}")
        return

    pretty("MCP Contact Research Results", companies_with_contacts)

    if not companies_with_contacts:
        print("\n⚠ No contacts found via MCP.\nStopping workflow.")
        return

    # ============================================================
    # STEP 3 → MESSAGE GENERATION (GPT ONLY)
    # ============================================================
    print("\n=== RUNNING MESSAGE GENERATION ===\n")

    msg_agent = create_message_generation_agent()
    msg_tool = msg_agent.tools[0]

    try:
        final_output = msg_tool._run(
            companies=companies_with_contacts,
            message_type="cold_email"
        )
    except Exception as e:
        print(f"\n❌ Message generation failed: {str(e)}")
        return

    pretty("FINAL OUTPUT (EMAILS)", final_output)


if __name__ == "__main__":
    main()
