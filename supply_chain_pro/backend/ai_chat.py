"""backend/ai_chat.py — Claude-powered supply chain Q&A assistant"""
import requests
import json


def ask_ai_assistant(user_question: str, data_context: str, history: list) -> str:
    """Call Claude API to answer supply chain questions with data context."""
    system_prompt = f"""You are SupplyIQ — an expert AI supply chain analyst assistant.
You have access to the following real-time supply chain data summary:

{data_context}

Answer questions clearly and concisely. Give actionable recommendations.
Use numbers from the context when available. Keep responses under 200 words.
Format key insights as bullet points when helpful."""

    # Build message history
    messages = []
    for msg in history[-6:]:  # last 3 turns
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_question})

    try:
        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"Content-Type": "application/json"},
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 512,
                "system": system_prompt,
                "messages": messages,
            },
            timeout=30,
        )
        data = response.json()
        if "content" in data and data["content"]:
            return data["content"][0]["text"]
        return "I couldn't fetch a response. Check your network connection."
    except Exception as e:
        return f"AI assistant unavailable: {str(e)[:100]}"
