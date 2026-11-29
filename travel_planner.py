import os
from crewai import Agent, Task, Crew

# Optional: load from a .env file if you use python-dotenv
# from dotenv import load_dotenv
# load_dotenv()

# Ensure the environment variables are set before running
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable is not set.")

# CrewAI automatically reads the MODEL environment variable if set,
# or you can explicitly pass llm=os.getenv("MODEL", "openai/gpt-4o-mini") to the Agent.
model_name = os.getenv("MODEL", "openai/gpt-4o-mini")

# 1. Get user input
city = input("Which city? ").strip()

# 2. Define the Agent
planner = Agent(
    role="Local City Travel Concierge",
    goal="Recommend 3 must-visit places in {city} with practical, punchy insider tips.",
    backstory=(
        "You are a seasoned travel editor who writes crisp, no-fluff city guides for busy travelers. "
        "You skip generic tourist traps and focus on iconic landmarks and authentic experiences, "
        "always pairing each recommendation with a specific, practical tip on timing or what to look for."
    ),
    llm=model_name,
    verbose=True
)

# 3. Define the Task
task = Task(
    description=(
        "Identify the top 3 places to visit in {city}. "
        "For each place, provide its name followed by a short, practical highlight or timing tip."
    ),
    expected_output=(
        "A numbered list of exactly 3 items, with no introductory or concluding text. "
        "Each item must follow this exact single-line format:\n"
        "1. [Place Name] - [one concise phrase describing the highlight and best time/tip to visit]"
    ),
    agent=planner
)

# 4. Assemble and run the Crew
crew = Crew(
    agents=[planner],
    tasks=[task]
)

result = crew.kickoff(inputs={"city": city})
print("\n--- Final Recommendations ---")
print(result)