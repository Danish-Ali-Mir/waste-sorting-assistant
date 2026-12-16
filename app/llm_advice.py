"""LLM component: turns a predicted material into structured disposal advice.

Default provider is Ollama (free, runs locally). If Ollama is unreachable or returns
something unusable, fixed template advice is returned so the demo never breaks.

Environment variables:
  LLM_PROVIDER   ollama (default) | template | anthropic (optional, paid)
  OLLAMA_MODEL   model name from `ollama list` (default: qwen2.5:3b)
  OLLAMA_URL     default http://localhost:11434
"""
import json
import os

import requests

from app.labels import to_category

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
ANTHROPIC_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """You are a practical household waste-sorting assistant.

You will receive a JSON object with:
- "material": one of cardboard, glass, metal, paper, plastic, trash
- "category": "recyclable" (cardboard, glass, metal, paper, plastic) or "general_trash" (trash)
- "confidence": the image classifier's confidence between 0 and 1
- "location": the user's city or country, or null

The material label comes from an image classifier and may be wrong. You cannot see the photo.

Respond with ONLY a JSON object, no markdown fences, with exactly these keys:
{
  "bin": "which bin or collection stream this usually goes in (1 sentence)",
  "preparation": ["1-3 short steps, e.g. rinse, flatten, remove cap"],
  "reuse_tip": "one specific, realistic reuse idea (1-2 sentences)",
  "note": "one short reminder that rules vary and the user should check local recycling guidelines"
}

Rules:
- Give general guidance only. Never claim to know the exact local rules.
- Your "bin" answer must be consistent with "category".
- If a location is given, mention common practice there only when you are confident; otherwise stay general.
- If category is "general_trash", explain that it is general waste and suggest checking whether any part is recyclable or hazardous (e.g. batteries, electronics).
- If confidence is below 0.8, add a short caution in "note" that the identification may be wrong.
- Keep the tone friendly and concise."""

NOTE = "Recycling rules vary by place, so please check your local guidelines."

# Fixed fallback advice, used when no LLM is available
TEMPLATES = {
    "cardboard": {"bin": "Put it in the paper and cardboard recycling.",
                  "preparation": ["Remove tape and plastic labels.", "Flatten the box.", "Keep it dry."],
                  "reuse_tip": "Use it as storage boxes, drawer dividers or packing material."},
    "glass": {"bin": "Put it in the glass recycling.",
              "preparation": ["Empty and rinse it.", "Remove lids and caps."],
              "reuse_tip": "Reuse jars and bottles for storage, vases or homemade candle holders."},
    "metal": {"bin": "Put it in the metal or mixed recycling.",
              "preparation": ["Empty and rinse it.", "Take care with sharp edges."],
              "reuse_tip": "Clean cans make good pen holders or small plant pots."},
    "paper": {"bin": "Put it in the paper recycling.",
              "preparation": ["Keep it clean and dry.", "Remove plastic or metal fasteners if possible."],
              "reuse_tip": "Use blank sides for notes or as wrapping paper."},
    "plastic": {"bin": "Put it in the plastic or mixed recycling.",
                "preparation": ["Empty and rinse it.", "Replace the cap if your local rules say so."],
                "reuse_tip": "Bottles can become watering cans, plant pots or organizers."},
    "trash": {"bin": "Put it in the general waste bin.",
              "preparation": ["Check whether any part is recyclable.",
                              "Keep batteries and electronics out of general waste."],
              "reuse_tip": "Reuse is limited for this item, but consider whether it can be repaired or donated."},
}


def _template_advice(material: str, confidence: float) -> dict:
    advice = dict(TEMPLATES.get(material, TEMPLATES["trash"]))
    advice["note"] = NOTE + (" The identification may be wrong." if confidence < 0.8 else "")
    return advice


def _parse(text: str) -> dict:
    """Parse the model's JSON reply and normalise its fields. Raises ValueError if unusable."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(text)
    if not isinstance(data, dict) or not data.get("bin"):
        raise ValueError("missing 'bin'")
    prep = data.get("preparation", [])
    if isinstance(prep, str):
        prep = [prep]
    return {
        "bin": str(data["bin"]),
        "preparation": [str(p) for p in prep][:3],
        "reuse_tip": str(data.get("reuse_tip", "")),
        "note": str(data.get("note") or NOTE),
    }


def _ask_ollama(payload: dict) -> str:
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload)},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.3},
        },
        timeout=120,  # the first request can be slow while the model loads
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _ask_anthropic(payload: dict) -> str:
    import anthropic  # optional and paid: only imported if LLM_PROVIDER=anthropic

    response = anthropic.Anthropic().messages.create(
        model=ANTHROPIC_MODEL, max_tokens=500, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": json.dumps(payload)}],
    )
    return "".join(b.text for b in response.content if b.type == "text")


def get_advice(material: str, confidence: float, location: str | None = None) -> dict:
    payload = {"material": material, "category": to_category(material),
               "confidence": round(confidence, 2), "location": location}
    if PROVIDER == "template":
        return {**_template_advice(material, confidence), "source": "template"}
    try:
        text = _ask_anthropic(payload) if PROVIDER == "anthropic" else _ask_ollama(payload)
        advice = _parse(text)
        # Enforce the low-confidence caution in code: small models sometimes ignore this prompt rule
        if confidence < 0.8 and "wrong" not in advice["note"].lower():
            advice["note"] += " The identification may be wrong."
        return {**advice, "source": PROVIDER}
    except Exception as exc:  # Ollama not running, model missing, bad JSON, timeout...
        print(f"[llm_advice] {PROVIDER} failed ({exc!r}); using template advice")
        return {**_template_advice(material, confidence), "source": "template"}