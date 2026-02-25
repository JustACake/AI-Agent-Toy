import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

def main():
    prompt = "Why is Boot.dev such a great place to learn backend development? Use one paragraph maximum."

    if api_key == None:
        raise RuntimeError("API Key for Gemini not found!")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
    model='gemini-2.5-flash',
    contents= prompt
    )

    if response.usage_metadata == None:
        raise RuntimeError("Missing Usage Metadata in Response")
    
    print(f"User prompt: {prompt}")
    print(f"Prompt tokens: {response.usage_metadata.prompt_token_count}")
    print(f"Response tokens: {response.usage_metadata.candidates_token_count}")
    print("Response:")
    print(response.text)

if __name__ == "__main__":
    main()
