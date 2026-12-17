
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("NVIDIA_API_KEY")

if not api_key:
    raise ValueError("NVIDIA_API_KEY is missing!")

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key
)

print("Connecting to NVIDIA Nemotron...")

response = client.chat.completions.create(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    messages=[
        {
            "role": "user",
            "content": "Hello Ultron! Introduce yourself in two sentences."
        }
    ],
    temperature=0.7,
    max_tokens=1024,
    stream=False
)

message = response.choices[0].message

print("\n===== NVIDIA RESPONSE =====")
print("Content:", message.content)
print("Reasoning:", getattr(message, "reasoning_content", None))
print("Finish reason:", response.choices[0].finish_reason)
print("Model:", response.model)
print("===========================")

if message.content:
    print("\nUltron:", message.content)
else:
    print("\nNo normal text response received. Inspect the diagnostic output above.")

