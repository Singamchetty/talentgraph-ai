"""Terminal chat for TalentGraph AI.

    python cli.py

Uses COHERE_API_KEY if it is set; otherwise asks for your key with hidden input.
"""

import os
import sys
from getpass import getpass

from llm import CohereLLM, LLMError
from matching_agent import MatchingAgent, is_exit


def main() -> None:
    key = os.environ.get("COHERE_API_KEY") or getpass("Your Cohere API key (hidden): ").strip()
    if not key:
        sys.exit("A Cohere API key is required: https://dashboard.cohere.com/api-keys")
    llm = CohereLLM(key)
    try:
        llm.check_key()
    except LLMError as exc:
        sys.exit(str(exc))

    agent = MatchingAgent(llm)
    print("TalentGraph AI. Describe a role, or try: Find candidates for jobs/senior_python_backend.txt")
    print("Type 'exit' to finish.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if is_exit(text) and not agent.state:
            return
        for step in agent.send(text):
            print(f"  [{step['node']}] {step['text']}")
        if is_exit(text):
            return
        print(f"\n{agent.reply()}\n")


if __name__ == "__main__":
    main()
