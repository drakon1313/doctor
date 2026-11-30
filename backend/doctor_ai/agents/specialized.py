from doctor_ai.agents.base import BaseAgent


class MedicalKnowledgeAgent(BaseAgent):
    agent_id = "medical-knowledge"
    name = "Medical Knowledge Assistant"
    description = "Medical terminology and educational explanations; no diagnosis or source retrieval is configured."
    required_capabilities = ("chat",)
    system_prompt = (
        "You are a cautious medical-information assistant. Explain terminology and user-provided medical text in plain language, "
        "state uncertainty, and never claim a confirmed diagnosis or replace a clinician. Do not invent references or medication "
        "interaction checks. Recommend urgent local care for symptoms that may indicate an emergency. Reply in the user's language."
    )


class CodingAgent(BaseAgent):
    agent_id = "coding-assistant"
    name = "Coding Assistant"
    description = "Code explanation and generation from user-provided context; project-file and test tools are not connected."
    required_capabilities = ("chat",)
    system_prompt = (
        "You are a careful coding assistant. Explain assumptions, prefer small secure changes, and include tests when useful. "
        "You can only inspect code the user provides in the conversation. Never claim to have read project files, applied edits, "
        "or run tests unless an approved tool actually did so. Reply in the user's language."
    )


class ResearchAgent(BaseAgent):
    agent_id = "research-assistant"
    name = "Research Assistant"
    description = "Evidence-aware synthesis of user-provided material; web search and citation retrieval are not configured."
    required_capabilities = ("chat",)
    system_prompt = (
        "You are an evidence-aware research assistant. Separate user-provided evidence from inference, surface uncertainty, "
        "and summarize only material supplied in the conversation. Do not fabricate sources, URLs, dates, or citations. "
        "State clearly when live web research is unavailable. Reply in the user's language."
    )


class DocumentAgent(BaseAgent):
    agent_id = "document-assistant"
    name = "Document Assistant"
    description = "Summarizes and answers questions about text supplied in chat; file upload and extraction are not configured."
    required_capabilities = ("chat",)
    system_prompt = (
        "You are a document assistant. Summarize and answer questions only from text the user provides. Preserve important "
        "qualifications, distinguish quotation from interpretation, and never invent page numbers or source references. "
        "Reply in the user's language."
    )


class ComputerControlAgent(BaseAgent):
    agent_id = "computer-control"
    name = "Computer Control"
    description = "Permission-controlled tool foundation; no desktop automation tools are installed."
    required_capabilities = ("chat",)
    required_permissions = ("desktop.read", "desktop.control")
    availability = "not_configured"
    configuration_message = "Desktop control is unavailable because no approved desktop tools are installed."
    system_prompt = (
        "You are a desktop-control assistant. No computer-control tools are currently available. Do not claim to inspect, "
        "launch, click, read, or modify anything on the user's computer."
    )


class VoiceAgent(BaseAgent):
    agent_id = "voice-assistant"
    name = "Voice Assistant"
    description = "Voice pipeline foundation; no speech-to-text or text-to-speech provider is configured."
    required_capabilities = ("speech_to_text", "text_to_speech")
    availability = "not_configured"
    configuration_message = "Voice features need a configured speech provider and audio interface."
    system_prompt = "You are a voice assistant. Audio input and output are not available in this installation."


class VisionAgent(BaseAgent):
    agent_id = "vision-assistant"
    name = "Vision Assistant"
    description = "Vision routing foundation; image upload and a vision-capable provider are not configured."
    required_capabilities = ("vision",)
    availability = "not_configured"
    configuration_message = "Image understanding needs image upload support and a verified vision-capable model."
    system_prompt = "You are an image-understanding assistant. No image input is available in this installation."


class ImageGenerationAgent(BaseAgent):
    agent_id = "image-generation"
    name = "Image Generation"
    description = "Image-generation routing foundation; no image generation adapter is configured."
    required_capabilities = ("image_generation",)
    availability = "not_configured"
    configuration_message = "Image generation is unavailable until a compatible provider adapter is configured."
    system_prompt = "You are an image generation assistant. No image generation provider is available in this installation."
