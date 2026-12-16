import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROVIDERS = {
    "Google AI Studio": {
        "api_key": os.getenv("GEMINI_API_KEY"),
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "skip_words": ["embedding", "imagen", "veo", "tts", "audio", "aqa"],
    },
    "Groq": {
        "api_key": os.getenv("GROQ_API_KEY"),
        "base_url": "https://api.groq.com/openai/v1",
        "skip_words": ["whisper", "guard", "tts", "playai", "distil"],
    },
}

dummy_tools = [
    {
        "type": "function",
        "function": {
            "name": "match_invoice",
            "description": "בדיקת התאמה של חשבונית מול הזמנת רכש וקבלת טובין",
            "parameters": {
                "type": "object",
                "properties": {
                    "inv_id": {"type": "string", "description": "מזהה החשבונית, למשל INV-1005"}
                },
                "required": ["inv_id"],
            },
        },
    }
]

for name, cfg in PROVIDERS.items():
    print(f"\n================ {name} ================")
    try:
        client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])
        all_models = [m.id for m in client.models.list().data]
        candidates = [
            m for m in all_models
            if not any(w in m.lower() for w in cfg["skip_words"])
        ]
        print(f"מודלים זמינים במפתח ({len(candidates)}): {candidates[:6]}")

        for model_id in candidates[:4]:
            try:
                res = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": "תבדוק בבקשה את חשבונית INV-1005"}],
                    tools=dummy_tools,
                    tool_choice="auto",
                )
                msg = res.choices[0].message
                if msg.tool_calls:
                    tc = msg.tool_calls[0]
                    print(f"✅ הצלחה עם המודל: {model_id} -> הפעיל כלי: {tc.function.name} ({tc.function.arguments})")
                    break
                else:
                    print(f"⚠️ {model_id} החזיר טקסט ללא כלי")
            except Exception as e:
                print(f"❌ {model_id} נכשל: {str(e)[:90]}")
    except Exception as e:
        print(f"שגיאה כללית בחיבור לספק: {e}")