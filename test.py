from core.llm import llm

response = llm.invoke("Hello, introduce yourself in 2 lines.")

print("\nMODEL OUTPUT:\n")

print(response.content)