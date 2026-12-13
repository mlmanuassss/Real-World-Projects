"""The language model behind one small interface, so tests can swap in a fake."""
import os, time


class ModelUnavailable(Exception):
    """The model could not be reached in time, after retries."""


class GeminiModel:
    def __init__(self, name, timeout_s=30, retries=2):
        from google import genai
        from google.genai import types
        self.name, self.retries, self.types = name, retries, types
        # the key is read from the environment, never from code or a file
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                                   http_options=types.HttpOptions(timeout=timeout_s * 1000))

    def generate(self, system, user, max_tokens=400):
        cfg = self.types.GenerateContentConfig(system_instruction=system, temperature=0,
                                               max_output_tokens=max_tokens)
        last = None
        for attempt in range(self.retries + 1):
            try:
                r = self.client.models.generate_content(model=self.name, contents=user,
                                                        config=cfg)
                u = r.usage_metadata
                return {"text": r.text or "", "in": u.prompt_token_count or 0,
                        "out": u.candidates_token_count or 0}
            except Exception as e:                      # busy, slow or rate limited
                last = e
                if not any(x in str(e) for x in ("429", "503", "500", "timed out",
                                                  "Timeout", "disconnected")):
                    break
                time.sleep(2 ** attempt)
        raise ModelUnavailable(str(last)[:200])
