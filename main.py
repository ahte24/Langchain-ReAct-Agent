from callbacks import AgentCallbackHandler
from sqlalchemy.orm.base import instance_dict
from langchain_classic.agents.format_scratchpad import format_log_to_str
from typing import List, Union
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.tools import Tool, render_text_description
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.agents.output_parsers import ReActSingleInputOutputParser

load_dotenv()
from langchain_core.prompts import PromptTemplate


@tool
def get_text_length(text: str) -> int:
    """Return length of a text by its characters"""
    clean_text = text.strip("'\n").strip('"')
    print("Here you can see i am getting called and working as find as i am...")
    return len(clean_text)


def find_tool_by_name(tools: List[Tool], tool_name: str) -> Tool:
    for tool in tools:
        if tool.name == tool_name:
            return tool
    raise ValueError(f"Tool with tool name {tool_name} not found.")


if __name__ == "__main__":
    print("Hello welcome to react langchain")
    tools = [get_text_length]

    templates = """
    Answer the following questions as best you can. You have access to the following tools:
 
    {tools}

    Use the following format:

    Question: the input question you must answer
    Thought: you should always think about what to do
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Begin!

    Question: {input}
    Thought: {agent_scratchpad}
    """

    prompt = PromptTemplate.from_template(template=templates).partial(
        tools=render_text_description(tools),
        tool_names=", ".join([t.name for t in tools]),
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", temperature=0, callbacks=[AgentCallbackHandler()]
    )

    intermediate_steps = []

    agent = (
        {
            "input": lambda x: x["input"],
            "agent_scratchpad": lambda x: format_log_to_str(x["agent_scratchpad"]),
        }
        | prompt
        | llm.bind(stop=["\nObservation"])
        | ReActSingleInputOutputParser()
    )
    agent_step = ""
    while not isinstance(agent_step, AgentFinish):

        agent_step: Union[AgentAction, AgentFinish] = agent.invoke(
            {
                "input": "What is the length of 'DOG' in characters?",
                "agent_scratchpad": intermediate_steps,
            }
        )
        print(agent_step)

        if isinstance(agent_step, AgentAction):
            tool_name = agent_step.tool
            tool_to_use = find_tool_by_name(tools, tool_name)
            tool_input = agent_step.tool_input
            observation = tool_to_use.func(str(tool_input))
            print(f"{observation=}")
            intermediate_steps.append((agent_step, str(observation)))

    if isinstance(agent_step, AgentFinish):
        print(agent_step.return_values)
