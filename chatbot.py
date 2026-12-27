"""
chatbot.py
==========
A multi-turn customer-support chatbot with tool calling, built with Gemini.

Tools available (same data as agent_plain.py):
  - get_order_status(order_id)   → real-time shipping status from in-memory DB
  - get_refund_policy(category)  → refund rules per product category

Unlike agent_plain.py (which delegates the tool-call loop to LangGraph),
this chatbot manages the loop manually so the full message history — including
tool calls and tool results — is preserved across turns. This is what makes
multi-turn evaluation possible with DeepEval.

chat() returns:
  - reply        : the final assistant text shown to the user
  - history      : updated message history to pass into the next turn
  - tools_called : list of (tool_name, args, result) for this turn

Usage:
    history = []
    reply, history, tools = chat("Where is order ORD-1042?", history)
    reply, history, tools = chat("What about the refund policy?", history)

How to run standalone:
    python chatbot.py
"""

from dotenv import load_dotenv

from config import GEMINI_MODEL

load_dotenv()

from google import genai
from google.genai import types

client = genai.Client()

# ---------------------------------------------------------------------------
# In-memory data (same as agent_plain.py)
# ---------------------------------------------------------------------------
ORDERS = {
    "ORD-1042": {"status": "Shipped",    "eta": "2026-05-13"},
    "ORD-2099": {"status": "Delivered",  "eta": "2026-05-08"},
    "ORD-7777": {"status": "Processing", "eta": "2026-05-15"},
}

REFUND_POLICIES = {
    "electronics": "Electronics can be returned within 15 days, unopened.",
    "clothing":    "Clothing can be returned within 30 days with tags attached.",
    "food":        "Food items are non-returnable for safety reasons.",
    "furniture":   "Furniture can be returned within 30 days if unassembled.",
}

# ---------------------------------------------------------------------------
# Tool definitions — passed to the Gemini API
# ---------------------------------------------------------------------------
TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_order_status",
                description="Look up the shipping status of a customer order by its ID.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The order ID, e.g. ORD-1042",
                        }
                    },
                    "required": ["order_id"],
                },
            ),
            types.FunctionDeclaration(
                name="get_refund_policy",
                description="Return the refund/return policy for a product category.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "description": "Product category, e.g. electronics, clothing, food",
                        }
                    },
                    "required": ["category"],
                },
            ),
        ]
    )
]

# ---------------------------------------------------------------------------
# Tool executor
# ---------------------------------------------------------------------------
def _execute_tool(name: str, args: dict) -> str:
    if name == "get_order_status":
        order_id = args.get("order_id", "").upper()
        order = ORDERS.get(order_id)
        if not order:
            return f"No order found with ID {order_id}."
        return f"Order {order_id} is {order['status']}. ETA: {order['eta']}."

    if name == "get_refund_policy":
        category = args.get("category", "").lower()
        policy = REFUND_POLICIES.get(category)
        if not policy:
            return f"No refund policy on file for '{category}'."
        return policy

    return f"Unknown tool: {name}"

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a friendly and professional customer-support chatbot \
for ShopEasy, an online retail store.

You have access to two tools:
  - get_order_status : use whenever a customer asks about a specific order
  - get_refund_policy: use whenever a customer asks about returns or refunds

Rules:
- Always use the tools when you have the information needed to call them.
- Be concise and polite.
- Never discuss topics outside of ShopEasy customer support.
- Remember everything the customer tells you in the current conversation."""


# ---------------------------------------------------------------------------
# chat() — one user turn, returns reply + updated history + tools used
# ---------------------------------------------------------------------------
def chat(
    user_message: str,
    history: list[types.Content],
) -> tuple[str, list[types.Content], list[dict]]:
    """
    Send one user message, handle any tool calls, return the final reply.

    Returns:
        reply        : final assistant text
        history      : updated message list (include in next call)
        tools_called : list of {"name": ..., "args": ..., "result": ...}
                       for all tools the model called this turn
    """
    history = history + [
        types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
    ]
    tools_called = []

    while True:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=TOOLS,
                temperature=0,
            ),
        )

        candidate_content = response.candidates[0].content
        history = history + [candidate_content]

        function_calls = response.function_calls or []
        if not function_calls:
            reply = response.text or ""
            return reply, history, tools_called

        # Execute every tool the model requested, then loop back
        response_parts = []
        for fc in function_calls:
            args = dict(fc.args or {})
            result = _execute_tool(fc.name, args)
            tools_called.append({
                "name":   fc.name,
                "args":   args,
                "result": result,
            })
            response_parts.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response={"result": result},
                )
            )

        history = history + [types.Content(role="user", parts=response_parts)]


# ---------------------------------------------------------------------------
# Standalone interactive demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("ShopEasy Support Chatbot (with tools) — type 'quit' to exit\n")
    history = []
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        reply, history, tools = chat(user_input, history)
        if tools:
            for t in tools:
                print(f"  [tool] {t['name']}({t['args']}) → {t['result']}")
        print(f"Bot: {reply}\n")
