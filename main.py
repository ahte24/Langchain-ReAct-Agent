from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from callbacks import AgentCallbackHandler

load_dotenv()


@tool
def get_text_length(text: str) -> int:
    """Return length of a text by its characters"""
    clean_text = text.strip("'\n").strip('"')
    print("Here you can see i am getting called and working as fine as i am...")
    return len(clean_text)


if __name__ == "__main__":
    print("Hello, welcome to tool-calling LangChain!")

    tools = [get_text_length]
    tools_by_name = {t.name: t for t in tools}

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        callbacks=[AgentCallbackHandler()],
    )

    # Bind tools so the LLM knows about them natively
    llm_with_tools = llm.bind_tools(tools)

    # Conversation starts with a single human message
    messages = [HumanMessage(content="What is the length of 'DOG' in characters?")]

    # Agentic loop: keep going until the LLM stops requesting tool calls
    while True:
        ai_message: AIMessage = llm_with_tools.invoke(messages)
        messages.append(ai_message)
        print(ai_message)

        # If no tool calls were requested, we're done
        if not ai_message.tool_calls:
            print("\nFinal Answer:", ai_message.content)
            break

        # Execute each requested tool call and collect results
        for tool_call in ai_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id   = tool_call["id"]

            print(f"\nCalling tool '{tool_name}' with args: {tool_args}")

            selected_tool = tools_by_name.get(tool_name)
            if selected_tool is None:
                result = f"Error: tool '{tool_name}' not found."
            else:
                result = selected_tool.invoke(tool_args)

            print(f"Tool result: {result}")

            # Feed the result back into the conversation as a ToolMessage
            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_id)
            )
