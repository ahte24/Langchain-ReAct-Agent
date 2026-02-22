# Load environment variables (e.g., API keys) from a .env file
from dotenv import load_dotenv

load_dotenv()

# LangChain utilities for initializing chat models and defining tools
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Core message types used to build the conversation history for the agent
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

# LangSmith decorator for tracing and monitoring agent executions
from langsmith import traceable

# ─── Constants ────────────────────────────────────────────────────────────────

# Safety limit: stop the agent loop after this many iterations to prevent
# infinite loops in case the model never produces a final answer
MAX_ITERATIONS = 10

# The LLM model identifier to use (Ollama-hosted Qwen 1.7b in this case)
MODEL = "qwen3:1.7b"


# ─── Tool Definitions ─────────────────────────────────────────────────────────
# Tools are Python functions exposed to the LLM via .bind_tools().
# The LLM can decide to "call" these tools and we execute them manually inside
# the agent loop, then feed the results back as ToolMessages.


@tool
def get_product_price(product: str) -> float:
    """Look up the prices of a product in the catelog."""
    print(f"    >>Executing get_product_price(Product: {product})")

    # Simulated product catalog with hard-coded prices
    prices = {
        "laptop": 1299.99,
        "headphone": 149.95,
        "keyboard": 89.50,
        "mobile": 890.49,
    }

    # Return the price for the requested product, or 0 if not found
    return prices.get(product, 0)


@tool
def apply_discount(product_price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >>Executing apply_discount({product_price}, {discount_tier})")

    # Discount percentages mapped to each membership tier
    discount_percentages = {
        "bronze": 5,  # 5% off
        "silver": 12,  # 12% off
        "gold": 23,  # 23% off
    }

    # Look up the discount rate (default to 0% if tier is unrecognised)
    discount = discount_percentages.get(discount_tier, 0)

    # Apply the discount and round to 2 decimal places for currency
    return round(product_price * (1 - discount / 100), 2)


# ─── Agent Loop ───────────────────────────────────────────────────────────────


@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    """
    Run a ReAct-style agent loop using LangChain's .bind_tools() approach.

    The loop works as follows:
      1. Send the current message history to the LLM (which has tools bound).
      2. If the LLM responds with tool_calls, execute each tool and append
         the results as ToolMessages, then loop again.
      3. If the LLM responds with plain text (no tool calls), that is the
         final answer – return it.
      4. Stop after MAX_ITERATIONS to avoid runaway loops.
    """
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tool = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant."
                "You have access to a product catelog tool"
                "and a discount tool.\n\n"
                "STRICT RULES - you must follow there exactly:\n"
                "1. NEVER guess or assume any product price."
                "you MUST call get_product_price first to get the real price\n"
                "2. Only call applly_discount AFTER you have received"
                "a price from get_product_price. pass the exact price"
                "return by get_product_price - DO NOT pass a made-up number."
                "3. NEVER calculate discount yourself using math."
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier,"
                "ask them which tier to use - DO NOT assume one."
            )
        ),
        HumanMessage(content=question),
    ]
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        ai_message = llm_with_tool.invoke(messages)
        tool_call = ai_message.tool_calls

        if not tool_call:
            # print(f"\nFinal answer: {ai_message.content}.")
            return ai_message.content

        tool_call = tool_call[0]
        tool_name = tool_call.get("name")
        tool_call_id = tool_call.get(id)
        tool_args = tool_call.get("args", {})

        print(f"[Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool with '{tool_name}' not found")

        observation = tool_to_use.invoke(tool_args)
        print(f"[Tool Result] {observation}")
        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=str(tool_call_id))
        )

    print("ERROR: Max iterations reached without a final answer")
    return None


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Hello Langchain Agent (.blend_tools)")
    print()
    # Run the agent with a sample question that requires two tool calls:
    # first to look up the price, then to apply the gold discount
    print(run_agent("What is the price of the laptop after applying a gold discount?"))
