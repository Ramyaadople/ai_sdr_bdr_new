import json
from agents.company_discovery import create_company_discovery_agent
from agents.contact_research import create_contact_research_agent
from agents.message_generation import create_message_generation_agent

from mcp_client import MCPClient

INDUSTRY = "AI"
SIZE_RANGE = "startup"
LOCATION = "USA"

MAX_TEST_COMPANIES = 5


def pretty(title, data):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(json.dumps(data, indent=4))
    print()


def main():

    print("\n=== INITIALIZING MCP CLIENT ===\n")
    mcp = MCPClient()


    # -------------------------------------------------
    # STEP 1: COMPANY DISCOVERY (MCP ONLY)
    # -------------------------------------------------
    print("\n=== RUNNING COMPANY DISCOVERY ===\n")

    discovery_agent = create_company_discovery_agent(mcp)
    discovery_tool = discovery_agent.tools[0]

    companies = discovery_tool._run(
        industry=INDUSTRY,
        size_range=SIZE_RANGE,
        location=LOCATION
    )

    pretty("MCP Company Discovery Results", companies)

    if not companies:
        print("[STOP] No companies found via MCP. Halting workflow.")
        return

    companies = companies[:MAX_TEST_COMPANIES]


    # -------------------------------------------------
    # STEP 2: CONTACT RESEARCH (MCP ONLY)
    # -------------------------------------------------
    print("\n=== RUNNING CONTACT RESEARCH ===\n")

    contact_agent = create_contact_research_agent(mcp)
    contact_tool = contact_agent.tools[0]

    companies_with_contacts = contact_tool._run(
        companies=companies,
        target_roles=[
            "CEO", "CTO", "Founder", "Head of Engineering"
        ]
    )

    pretty("MCP Contact Research Results", companies_with_contacts)

    if not companies_with_contacts:
        print("[STOP] No MCP contacts found. Halting workflow.")
        return


    # -------------------------------------------------
    # STEP 3: MESSAGE GENERATION (GPT ONLY IF MCP SUCCESSFUL)
    # -------------------------------------------------
    print("\n=== RUNNING MESSAGE GENERATION ===\n")

    msg_agent = create_message_generation_agent()
    msg_tool = msg_agent.tools[0]

    final_output = msg_tool._run(
        companies=companies_with_contacts,
        message_type="cold_email"
    )

    pretty("Final Output (Messages Only for MCP Contacts)", final_output)



if __name__ == "__main__":
    main()
