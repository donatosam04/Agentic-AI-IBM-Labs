AI Math Assistant — LangChain Tool Calling

Built as part of the **IBM Agentic AI Hands-on** learning path on IBM Skills Network.

This project demonstrates how to build an AI agent that understands natural language math queries like *"add 25 and 15, then multiply by 2"* by using LangChain's tool calling framework.

---

 What This Project Covers

| Concept | Description |
|---|---|
| `Tool` class | Wrapping Python functions as LangChain tools |
| `@tool` decorator | Modern way to define structured tools |
| `initialize_agent` | Legacy agent creation with ReAct reasoning |
| `create_react_agent` | LangGraph-based agent (recommended, modern) |
| Multi-tool orchestration | Agent selects the right tool per query |
| Wikipedia integration | Combining web search with math computation |

---

 Tools Implemented

| Tool | Description |
|---|---|
| `add_numbers` | Sums all numbers extracted from a string |
| `add_numbers_with_options` | Sum with optional absolute value flag |
| `sum_numbers_from_text` | Returns sum as float (simpler version) |
| `sum_numbers_with_complex_output` | Handles decimals and negatives |
| `subtract_numbers` | Legacy subtraction (negates first number) |
| `new_subtract_numbers` | Standard subtraction: a - b - c |
| `multiply_numbers` | Product of all extracted numbers |
| `divide_numbers` | Sequential division: a / b / c |
| `calculate_power` | Computes x^y from natural language input |
| `search_wikipedia` | Fetches Wikipedia summaries for queries |

---

 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/DonatoSam/agentic-ai-ibm-labs.git
cd agentic-ai-ibm-labs
```

### 2. Install dependencies
```bash
pip install langchain==0.3.23 langchain-ibm==0.3.10 langchain-community==0.3.16 \
            langchain-openai==0.3.16 langgraph==0.6.1 wikipedia==1.4.0 openai==1.77.0
```

### 3. Set up API keys

Open `ai_math_assistant.py` and fill in your credentials in **Section 3**:

```python
# Option A: IBM Watsonx
llm = ChatWatsonx(
    model_id="ibm/granite-4-h-small",
    url="https://us-south.ml.cloud.ibm.com",
    project_id="YOUR_PROJECT_ID",
    api_key="YOUR_WATSONX_API_KEY",
)

# Option B: OpenAI (easier for local use)
llm_ai = ChatOpenAI(
    model="gpt-4.1-nano",
    api_key="YOUR_OPENAI_API_KEY",
)
```

### 4. Run

```bash
# Run tool unit tests (no API key needed)
python ai_math_assistant.py

# Then uncomment the demo functions in main() and re-run
```

---

 Sample Outputs

```
TOOL UNIT TESTS
  add_numbers                         | ✅ PASS
  sum_numbers_from_text               | ✅ PASS
  subtract_numbers                    | ✅ PASS
  new_subtract_numbers                | ✅ PASS
  multiply_numbers                    | ✅ PASS
  divide_numbers                      | ✅ PASS
  calculate_power (^)                 | ✅ PASS
  calculate_power (words)             | ✅ PASS
```

**Agent responding to natural language:**
```
Q: What is 25 divided by 4?
A: Twenty-five divided by four is 6.25.

Q: What is the population of Canada? Multiply it by 0.75
A: The current population of Canada is approximately 41.5 million.
   Multiplying by 0.75 gives approximately 31.125 million.
```

---

 Project Structure

```
agentic-ai-ibm-labs/
│
├── ai_math_assistant.py   # Main script — all tools + agent demos
└── README.md
```

---

 Key Learnings

- The `@tool` decorator is the modern, recommended approach over the `Tool` class
- `create_react_agent` (LangGraph) is preferred over the deprecated `initialize_agent`
- Tool descriptions matter — the LLM reads them to decide which tool to use
- Different LLMs handle structured/complex tool outputs differently (GPT handles better than Granite for dict outputs)
- Combining Wikipedia search + math tools enables real-world multi-step reasoning

