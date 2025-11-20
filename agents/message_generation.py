from crewai import Agent
from crewai.tools import BaseTool
from typing import Any, List
from pydantic import BaseModel, Field
import openai
import os
from dotenv import load_dotenv
load_dotenv()



class MessageGenerationInput(BaseModel):
    companies: List[dict] = Field(description="List of companies with contacts to generate messages for")
    message_type: str = Field(
        default="cold_email",
        description="Type of message to generate (cold_email, linkedin_message, follow_up)"
    )


class MessageGenerationTool(BaseTool):
    name: str = "generate_messages"
    description: str = "Create personalized outreach for contacts (ONLY if MCP provided real contact data)"
    args_schema: type[BaseModel] = MessageGenerationInput
    client: Any = None

    def __init__(self):
        super().__init__()
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # ------------------------------------------------------------
    # MAIN RUN (STRICT: only run if MCP found real contacts)
    # ------------------------------------------------------------
    def _run(self, companies, message_type="cold_email") -> list:
        if not isinstance(companies, list):
            print("[STOP] Message generation expected list of companies.")
            return []

        if not companies:
            print("[STOP] No companies provided to message generation.")
            return []

        # strict validation: ensure MCP provided real contacts
        for company in companies:
            contacts = company.get("contacts", [])
            if not contacts:
                print(f"[STOP] No MCP contacts found for {company.get('name', '')}. "
                      "Message generation aborted.")
                return []

            # Ensure required contact fields exist
            for contact in contacts:
                if not all(contact.get(f) for f in ["first_name", "last_name", "title"]):
                    print(f"[STOP] Required contact fields missing for {company.get('name', '')}. "
                          "Message generation aborted.")
                    return []

        # MCP PASSED — Now GPT is allowed to generate messages
        for company in companies:
            for contact in company.get("contacts", []):
                message = self._generate_personalized_message(contact, company, message_type)
                contact["generated_message"] = message
                contact["message_quality_score"] = self._calculate_message_quality(message, company)

        return companies

    # ------------------------------------------------------------
    # MESSAGE TYPE ROUTER
    # ------------------------------------------------------------
    def _generate_personalized_message(self, contact, company, message_type):
        context = self._build_message_context(contact, company)

        if message_type == "linkedin_message":
            return self._generate_linkedin_message(context)

        # default = cold email
        return self._generate_cold_email(context)

    # ------------------------------------------------------------
    # BUILD CONTEXT FOR GPT
    # ------------------------------------------------------------
    def _build_message_context(self, contact, company):
        triggers = company.get("trigger_events", [])
        primary_trigger = triggers[0] if triggers else None

        return {
            "contact_name": contact.get("first_name", ""),
            "contact_title": contact.get("title", ""),
            "company_name": company.get("name", ""),
            "industry": company.get("industry", ""),
            "primary_trigger": primary_trigger,
            "trigger_count": len(triggers)
        }

    # ------------------------------------------------------------
    # GPT EMAIL GENERATION
    # ------------------------------------------------------------
    def _generate_cold_email(self, context):
        trigger_text = ""
        if context["primary_trigger"]:
            trigger_text = (
                f"I noticed {context['company_name']} "
                f"{context['primary_trigger']['description'].lower()}."
            )

        prompt = f"""
Write a personalized cold email:

Contact: {context['contact_name']}, {context['contact_title']} at {context['company_name']}
Industry: {context['industry']}
Context: {trigger_text}

Requirements:
- Subject line referencing the trigger event
- Greeting with first name
- Opening that demonstrates research
- Clear value proposition
- Call-to-action
- Max 120 words

Format as:
SUBJECT: ...
BODY: ...
""".strip()

        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=300
        )

        return self._parse_email_response(response.choices[0].message.content)

    # ------------------------------------------------------------
    # GPT LINKEDIN MESSAGE GENERATION
    # ------------------------------------------------------------
    def _generate_linkedin_message(self, context):
        prompt = f"""
Write a concise LinkedIn connection request (max 300 characters):

Contact: {context['contact_name']} at {context['company_name']}
Trigger/Event: {context.get('primary_trigger', {}).get('description', '')}

Be professional, mention their company activity, avoid sales pitch.
""".strip()

        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=120
        )

        return {
            "subject": "LinkedIn Connection Request",
            "body": response.choices[0].message.content.strip(),
        }

    # ------------------------------------------------------------
    # PARSE EMAIL FORMAT
    # ------------------------------------------------------------
    def _parse_email_response(self, response):
        lines = response.strip().split("\n")
        subject = ""
        body_lines = []

        for line in lines:
            if line.startswith("SUBJECT:"):
                subject = line.replace("SUBJECT:", "").strip()
            elif line.startswith("BODY:"):
                body_lines.append(line.replace("BODY:", "").strip())
            elif body_lines:
                body_lines.append(line)

        return {"subject": subject, "body": "\n".join(body_lines).strip()}

    # ------------------------------------------------------------
    # MESSAGE QUALITY SCORE
    # ------------------------------------------------------------
    def _calculate_message_quality(self, message, company):
        score = 0
        body = message.get("body", "").lower()
        subject = message.get("subject", "").lower()

        if company.get("name", "").lower() in subject:
            score += 25
        if company.get("trigger_events") and any(
            t.get("type", "") in body for t in company["trigger_events"]
        ):
            score += 30
        if len(body.split()) <= 120:
            score += 20
        if any(word in body for word in ["call", "meeting", "discuss", "connect"]):
            score += 25

        return score


def create_message_generation_agent():
    return Agent(
        role="Personalization Specialist",
        goal="Generate high-quality personalized outreach ONLY when MCP provides real data.",
        backstory="Expert at crafting personalized messages — but only for valid MCP contacts.",
        tools=[MessageGenerationTool()],
        verbose=True,
    )
