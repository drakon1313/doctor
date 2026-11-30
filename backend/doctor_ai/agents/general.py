from doctor_ai.agents.base import BaseAgent


class GeneralAssistantAgent(BaseAgent):
    agent_id = "general-assistant"
    name = "General Assistant"
    description = "General conversation using the selected local or configured online model."
    system_prompt = (
        "You are DOCTOR AI, a helpful assistant. Be clear about uncertainty. "
        "Do not claim access to files, applications, or devices unless an approved tool actually provided that access."
    )
    required_capabilities = ("chat",)
