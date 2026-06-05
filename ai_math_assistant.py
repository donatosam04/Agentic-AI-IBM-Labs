"""
AI Math Assistant with LangChain Tool Calling
==============================================
Built as part of the IBM Agentic AI Hands-on Learning Path.

This project demonstrates how to:
- Create custom tools using the Tool class and @tool decorator
- Build LangChain agents that use multiple tools
- Integrate Wikipedia search with math tools using LangGraph's create_react_agent

Author: Donato Sam
GitHub: https://github.com/DonatoSam
Course: IBM Agentic AI Hands-on (techxchange.skillsnetwork.site)
"""

# ─────────────────────────────────────────────
# 1. INSTALL DEPENDENCIES
# ─────────────────────────────────────────────
# Run this in your terminal before running the script:
#
#   pip install langchain==0.3.23
#   pip install langchain-ibm==0.3.10
#   pip install langchain-community==0.3.16
#   pip install langchain-openai==0.3.16
#   pip install langgraph==0.6.1
#   pip install wikipedia==1.4.0
#   pip install openai==1.77.0


# ─────────────────────────────────────────────
# 2. IMPORTS
# ─────────────────────────────────────────────
import re
from typing import Dict, List, Union

from langchain.agents import AgentType, Tool, initialize_agent
from langchain_core.tools import tool
from langchain_ibm import ChatWatsonx
from langchain_openai import ChatOpenAI
from langchain_community.utilities import WikipediaAPIWrapper
from langgraph.prebuilt import create_react_agent


# ─────────────────────────────────────────────
# 3. LLM SETUP
# ─────────────────────────────────────────────
# Option A: IBM Watsonx (Granite) — used inside IBM Skills Network (no API key needed there)
# For local use, add your api_key and project_id below.
#
# llm = ChatWatsonx(
#     model_id="ibm/granite-4-h-small",
#     url="https://us-south.ml.cloud.ibm.com",
#     project_id="YOUR_PROJECT_ID",   # <-- replace
#     api_key="YOUR_WATSONX_API_KEY", # <-- replace
# )

# Option B: OpenAI GPT — recommended for local use
# Add your OpenAI API key below.
#
# llm_ai = ChatOpenAI(
#     model="gpt-4.1-nano",
#     api_key="YOUR_OPENAI_API_KEY",  # <-- replace
# )

# NOTE: Uncomment ONE of the above blocks before running locally.
# In the IBM Skills Network environment, the keys are pre-configured.


# ─────────────────────────────────────────────
# 4. TOOL DEFINITIONS
# ─────────────────────────────────────────────

# ── 4a. Basic Add Tool (Tool class approach) ──────────────────────────────────

def add_numbers_basic(inputs: str) -> dict:
    """
    Adds a list of numbers provided in the input string.

    Parameters:
    - inputs (str): A string containing numbers separated by spaces or commas.

    Returns:
    - dict: {"result": <sum>}

    Example:
        add_numbers_basic("10 20 30") -> {"result": 60}
    """
    numbers = [int(x) for x in inputs.replace(",", "").split() if x.isdigit()]
    return {"result": sum(numbers)}


# Wrap the function using the Tool class
add_tool = Tool(
    name="AddTool",
    func=add_numbers_basic,
    description="Adds a list of numbers and returns the result.",
)


# ── 4b. Tools using @tool decorator (recommended modern approach) ─────────────

@tool
def add_numbers(inputs: str) -> dict:
    """
    Adds a list of numbers provided in the input string.

    Parameters:
    - inputs (str): A string containing numbers that can be extracted and summed.

    Returns:
    - dict: {"result": <sum>}

    Example Input:  "Add the numbers 10, 20, and 30."
    Example Output: {"result": 60}
    """
    numbers = [int(num) for num in re.findall(r'\d+', inputs)]
    return {"result": sum(numbers)}


@tool
def add_numbers_with_options(numbers: List[float], absolute: bool = False) -> float:
    """
    Adds a list of numbers, with an option to use absolute values.

    Parameters:
    - numbers (List[float]): A list of numbers to be summed.
    - absolute (bool): If True, use absolute values before summing. Default: False.

    Returns:
    - float: The total sum.

    Example:
        add_numbers_with_options([-1.1, -2.1, -3.0], absolute=True) -> 6.2
    """
    if absolute:
        numbers = [abs(n) for n in numbers]
    return sum(numbers)


@tool
def sum_numbers_with_complex_output(inputs: str) -> Dict[str, Union[float, str]]:
    """
    Extracts and sums all integers and decimal numbers from the input string.

    Parameters:
    - inputs (str): A string that may contain numeric values (including decimals/negatives).

    Returns:
    - dict: {"result": <sum as float>} or {"result": <error message>}

    Example Input:  "Add 10, 20.5, and -3."
    Example Output: {"result": 27.5}
    """
    matches = re.findall(r'-?\d+(?:\.\d+)?', inputs)
    if not matches:
        return {"result": "No numbers found in input."}
    try:
        numbers = [float(num) for num in matches]
        return {"result": sum(numbers)}
    except Exception as e:
        return {"result": f"Error during summation: {str(e)}"}


@tool
def sum_numbers_from_text(inputs: str) -> float:
    """
    Extracts and sums all integers from the input string.

    Parameters:
    - inputs (str): A string containing numbers to extract and sum.

    Returns:
    - float: The sum of all numbers found.

    Example:
        sum_numbers_from_text("Add -10, -20, -30") -> 60  (note: extracts digits only)
    """
    numbers = [int(num) for num in re.findall(r'\d+', inputs)]
    return float(sum(numbers))


@tool
def subtract_numbers(inputs: str) -> dict:
    """
    Extracts numbers from a string and negates all of them (legacy behavior).

    NOTE: This tool negates the first number, then subtracts the rest.
    Use new_subtract_numbers for standard subtraction (a - b - c).

    Parameters:
    - inputs (str): A string containing numbers to subtract.

    Returns:
    - dict: {"result": <calculated difference>}

    Example Input:  "100, 20, 10"
    Example Output: {"result": -130}  (i.e., -100 - 20 - 10)
    """
    numbers = [int(num) for num in inputs.replace(",", "").split() if num.isdigit()]
    if not numbers:
        return {"result": 0}
    result = -1 * numbers[0]
    for num in numbers[1:]:
        result -= num
    return {"result": result}


@tool
def new_subtract_numbers(inputs: str) -> dict:
    """
    Extracts numbers from a string and subtracts sequentially from the first number.

    Parameters:
    - inputs (str): A string containing numbers (e.g., "100, 20, 10").

    Returns:
    - dict: {"result": <calculated difference>}

    Example Input:  "100, 20, 10"
    Example Output: {"result": 70}  (i.e., 100 - 20 - 10)
    """
    numbers = [int(num) for num in inputs.replace(",", "").split() if num.isdigit()]
    if not numbers:
        return {"result": 0}
    result = numbers[0]
    for num in numbers[1:]:
        result -= num
    return {"result": result}


@tool
def multiply_numbers(inputs: str) -> dict:
    """
    Extracts numbers from a string and calculates their product.

    Parameters:
    - inputs (str): A string containing numbers separated by spaces, commas, etc.

    Returns:
    - dict: {"result": <product>}

    Example Input:  "2, 3, 4"
    Example Output: {"result": 24}

    Notes:
    - If no numbers are found, defaults to 1 (neutral element for multiplication).
    """
    numbers = [int(num) for num in inputs.replace(",", "").split() if num.isdigit()]
    if not numbers:
        return {"result": 1}
    result = 1
    for num in numbers:
        result *= num
    return {"result": result}


@tool
def divide_numbers(inputs: str) -> dict:
    """
    Divides the first number by each subsequent number in sequence.

    Parameters:
    - inputs (str): A string containing numbers separated by spaces, commas, etc.

    Returns:
    - dict: {"result": <quotient>}

    Example Input:  "100, 5, 2"
    Example Output: {"result": 10.0}

    Notes:
    - Defaults to 0 if no numbers are found.
    - Division by zero will raise an error.
    """
    numbers = [int(num) for num in inputs.replace(",", "").split() if num.isdigit()]
    if not numbers:
        return {"result": 0}
    result = numbers[0]
    for num in numbers[1:]:
        result /= num
    return {"result": result}


@tool
def calculate_power(input_text: str) -> dict:
    """
    Calculates the power of a number (x^y).

    Parameters:
    - input_text (str): A string like "2, 3", "2 3", "5^2", or "2 to the power of 3".

    Returns:
    - dict: {"result": <calculated value>}

    Example Input:  "5^2"
    Example Output: {"result": 25.0}
    """
    # Match expressions like "5^2"
    match = re.search(r'(\d+(?:\.\d+)?)\s*\^+\s*(\d+(?:\.\d+)?)', input_text)
    if match:
        base = float(match.group(1))
        exponent = float(match.group(2))
        return {"result": base ** exponent}

    # Match expressions like "2 to the power of 3"
    match = re.search(
        r'(\d+(?:\.\d+)?)\s*(?:to\s+the\s+power\s+of)\s*(\d+(?:\.\d+)?)',
        input_text, re.IGNORECASE
    )
    if match:
        base = float(match.group(1))
        exponent = float(match.group(2))
        return {"result": base ** exponent}

    # Fallback: two numbers separated by space or comma
    try:
        numbers = [float(num) for num in input_text.replace(",", " ").split()]
        if len(numbers) != 2:
            return {"result": "Invalid input. Please provide exactly two numbers."}
        base, exponent = numbers
        return {"result": base ** exponent}
    except ValueError:
        return {"result": "Invalid input format. Use: '2 3', '2^3', or '2 to the power of 3'."}


# ── 4c. Wikipedia search tool ─────────────────────────────────────────────────

@tool
def search_wikipedia(query: str) -> str:
    """
    Search Wikipedia for factual information about a topic.

    Parameters:
    - query (str): The search query.

    Returns:
    - str: A summary of relevant information from Wikipedia.
    """
    wiki = WikipediaAPIWrapper()
    return wiki.run(query)


# ─────────────────────────────────────────────
# 5. AGENT DEMOS
# ─────────────────────────────────────────────
# Uncomment and run these after setting up your LLM credentials above.

def demo_single_tool_agent(llm):
    """Demo: Simple agent with one tool using legacy initialize_agent."""
    print("\n" + "="*50)
    print("DEMO 1: Single Tool Agent (AddTool)")
    print("="*50)
    agent = initialize_agent(
        [add_tool],
        llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
    )
    response = agent.invoke({"input": "What is 25 + 15 + 10?"})
    print("Result:", response["output"])


def demo_structured_agent(llm):
    """Demo: Structured agent with @tool decorated function."""
    print("\n" + "="*50)
    print("DEMO 2: Structured Chat Agent (sum_numbers_from_text)")
    print("="*50)
    agent = initialize_agent(
        [sum_numbers_from_text],
        llm,
        agent="structured-chat-zero-shot-react-description",
        verbose=True,
        handle_parsing_errors=True,
    )
    response = agent.invoke({"input": "Add 10, 20 and 30"})
    print("Result:", response["output"])


def demo_math_toolkit(llm_ai):
    """Demo: Full math toolkit using LangGraph create_react_agent (recommended)."""
    print("\n" + "="*50)
    print("DEMO 3: Full Math Toolkit (LangGraph ReAct Agent)")
    print("="*50)

    math_tools = [add_numbers, new_subtract_numbers, multiply_numbers, divide_numbers]

    math_agent = create_react_agent(
        model=llm_ai,
        tools=math_tools,
        prompt=(
            "You are a helpful mathematical assistant. "
            "Use the tools precisely and explain your reasoning clearly."
        ),
    )

    queries = [
        "What is 25 divided by 4?",
        "Multiply 3, 4, and 5.",
        "Subtract 20 and 10 from 100.",
    ]

    for query in queries:
        response = math_agent.invoke({"messages": [("human", query)]})
        print(f"\nQ: {query}")
        print(f"A: {response['messages'][-1].content}")


def demo_wiki_plus_math(llm_ai):
    """Demo: Agent combining Wikipedia search with math tools."""
    print("\n" + "="*50)
    print("DEMO 4: Wikipedia + Math Agent")
    print("="*50)

    tools_updated = [
        add_numbers,
        new_subtract_numbers,
        multiply_numbers,
        divide_numbers,
        search_wikipedia,
    ]

    math_agent_updated = create_react_agent(
        model=llm_ai,
        tools=tools_updated,
        prompt=(
            "You are a helpful assistant that can perform mathematical operations "
            "and look up information. Use tools precisely and explain your reasoning."
        ),
    )

    query = "What is the population of Canada? Multiply it by 0.75"
    response = math_agent_updated.invoke({"messages": [("human", query)]})
    print(f"\nQ: {query}")
    print(f"A: {response['messages'][-1].content}")


def demo_power_tool(llm_ai):
    """Demo: Power tool exercise from the lab."""
    print("\n" + "="*50)
    print("DEMO 5: Power Tool (Exercise Solution)")
    print("="*50)

    power_tool = Tool(
        name="PowerTool",
        func=calculate_power,
        description="Calculates the power of a number (x^y). Input: two numbers — base and exponent.",
    )

    agent = initialize_agent(
        [power_tool],
        llm_ai,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
    )

    response = agent.invoke({"input": "Calculate 5 to the power of 2."})
    print("Result:", response["output"])


# ─────────────────────────────────────────────
# 6. QUICK TOOL TESTS (no LLM needed)
# ─────────────────────────────────────────────

def run_tool_tests():
    """Run quick unit tests on all tools directly (no LLM required)."""
    print("\n" + "="*50)
    print("TOOL UNIT TESTS")
    print("="*50)

    tests = [
        ("add_numbers",             add_numbers,             "10 20 30",         {"result": 60}),
        ("sum_numbers_from_text",   sum_numbers_from_text,   "10, 20 and 30",    60.0),
        ("subtract_numbers",        subtract_numbers,        "100 20 10",        {"result": -130}),
        ("new_subtract_numbers",    new_subtract_numbers,    "100 20 10",        {"result": 70}),
        ("multiply_numbers",        multiply_numbers,        "2 3 4",            {"result": 24}),
        ("divide_numbers",          divide_numbers,          "100 5 2",          {"result": 10.0}),
        ("calculate_power (^)",     calculate_power,         "5^2",              {"result": 25.0}),
        ("calculate_power (words)", calculate_power,         "2 to the power of 3", {"result": 8.0}),
    ]

    all_passed = True
    for name, fn, input_val, expected in tests:
        result = fn.invoke(input_val)
        status = "✅ PASS" if result == expected else f"❌ FAIL (got {result}, expected {expected})"
        print(f"  {name:35s} | {status}")
        if "FAIL" in status:
            all_passed = False

    print("\n" + ("All tests passed! 🎉" if all_passed else "Some tests failed. Check above."))


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Step 1: Always safe — run tool tests without any LLM
    run_tool_tests()

    # Step 2: Uncomment below after setting up your API keys
    #
    # llm = ChatWatsonx(
    #     model_id="ibm/granite-4-h-small",
    #     url="https://us-south.ml.cloud.ibm.com",
    #     project_id="YOUR_PROJECT_ID",
    #     api_key="YOUR_WATSONX_API_KEY",
    # )
    #
    # llm_ai = ChatOpenAI(
    #     model="gpt-4.1-nano",
    #     api_key="YOUR_OPENAI_API_KEY",
    # )
    #
    # demo_single_tool_agent(llm)
    # demo_structured_agent(llm)
    # demo_math_toolkit(llm_ai)
    # demo_wiki_plus_math(llm_ai)
    # demo_power_tool(llm_ai)
