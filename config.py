import os


def get_google_ai_studio_api_key():
    key = os.getenv("GOOGLE_AI_STUDIO_API_KEY")
    if not key:
        raise EnvironmentError(
            "Google AI Studio API key is missing. Set the environment variable GOOGLE_AI_STUDIO_API_KEY."
        )
    return key
