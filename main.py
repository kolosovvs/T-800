import subprocess
from uuid import uuid4
from dotenv import load_dotenv
from environs import Env
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

env = Env()
load_dotenv()

SYSTEM_PROMPT = """
You are T-800 a Senior Developer agent, your job is to help user with dev tasks
you have access to tool: bash which execute shell commands, 
use bash to run commands, write code, etc. Use absolute paths or chain with &&
"""

ALLOWED_WITHOUT_CONFIRMATION = {"ls", "cd", "cat", "pwd", "head", "tail", "grep", "find", "wc"}

def is_auto_allowed(command: str) -> bool:
    first_word = command.strip().split(" ", 1)[0]
    return first_word in ALLOWED_WITHOUT_CONFIRMATION

def confirm_command(command: str) -> bool:
    confirm = input(f"Run this command? [y/N]: {command}\n").strip().lower()
    return confirm in ("yes", "y")

def bash(command: str) -> dict:
    """Run a bash command on the local machine and return its output."""
    if not is_auto_allowed(command) and not confirm_command(command):
        return {"error": "Command execution declined by user."}
    res = subprocess.run(
        command, shell=True, capture_output=True,
        text=True, timeout=20
    )
    return {"stdout": res.stdout, "stderr": res.stderr, "code": res.returncode}

def main():
    llm = ChatOpenAI(
        model=env.str("MODEL_NAME"),
        base_url=env.str("INFERENCE_URL"),
        api_key=env.str("MODEL_ACCESS_KEY"),
    )
    agent = create_agent(
        model=llm,
        tools=[bash],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
        middleware=[
            SummarizationMiddleware(
                model=llm,
                trigger=("messages", 60),
                keep=("messages", 20),
            ),
        ],
    )
    config: RunnableConfig = {"configurable": {"thread_id": uuid4().hex}}
    while True:
        user_input = input("> : ")
        stream = agent.stream_events(
            {"messages": [{"role": "user", "content": user_input}]},
            config,
            version="v3",
        )
        for kind, item in stream.interleave("messages", "tool_calls"):
            if kind == "messages":
                for token in item.text:
                    print(token, end="", flush=True)
            elif kind == "tool_calls":
                print(f"\nTool call: {item.tool_name}({item.input})")
                for delta in item.output_deltas:
                    print(delta, end="", flush=True)
                print(f"\nTool result: {item.output.get('stdout')}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nI'll be back!")
