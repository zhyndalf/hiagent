# Deep Analysis: What Happens When `create_agent` is Called

## Overview

This document provides a comprehensive, detailed explanation of what happens internally when `weather_agent02.py` calls `create_agent()` from LangChain, and subsequently when `agent.invoke()` is executed.

## Source Code Location

The `create_agent` function is implemented in:
- **File**: `/root/miniconda3/lib/python3.13/site-packages/langchain/agents/factory.py`
- **Lines**: 569-1522

## Part 1: The `create_agent()` Call

### Phase 1: Model Initialization (lines 716-717)

```python
if isinstance(model, str):
    model = init_chat_model(model)
```

**What happens in your code:**
- You pass a `ChatOpenAI` instance directly
- This check is skipped since it's already an initialized model object
- The model is used as-is with your configuration:
  - API key: `DEEPSEEK_API_KEY`
  - Base URL: `DEEPSEEK_BASE_URL`
  - Model: `"deepseek-chat"`
  - Timeout: 20 seconds
  - Max retries: 0

### Phase 2: System Prompt Processing (lines 719-725)

```python
system_message: SystemMessage | None = None
if system_prompt is not None:
    if isinstance(system_prompt, SystemMessage):
        system_message = system_prompt
    else:
        system_message = SystemMessage(content=system_prompt)
```

**What happens in your code:**
- Your string `"You are a helpful assistant"` is converted into a `SystemMessage` object
- This message will be prepended to the conversation before each model call
- The SystemMessage structure:
  ```python
  SystemMessage(
      content="You are a helpful assistant",
      additional_kwargs={},
      response_metadata={}
  )
  ```

### Phase 3: Tool Setup and ToolNode Creation (lines 727-823)

**Step 3a: Tool Collection**
```python
if tools is None:
    tools = []
```

Your `get_weather` function is processed and converted into a `BaseTool` instance with:
- **Name**: `"get_weather"`
- **Description**: `"Get weather for a given city."`
- **Parameters schema**:
  ```json
  {
    "type": "object",
    "properties": {
      "city": {"type": "string"}
    },
    "required": ["city"]
  }
  ```

**Step 3b: ToolNode Creation** (lines 796-814)
```python
tool_node = ToolNode(
    tools=available_tools,
    wrap_tool_call=wrap_tool_call_wrapper,
    awrap_tool_call=awrap_tool_call_wrapper,
)
```

The `ToolNode` is responsible for:
- Storing tools in a `tools_by_name` dictionary: `{"get_weather": <BaseTool>}`
- Executing tool calls in parallel when the model requests them
- Wrapping tool execution with middleware (if any)
- Returning `ToolMessage` objects with results

### Phase 4: State Schema Resolution (lines 884-891)

```python
state_schemas: set[type] = {m.state_schema for m in middleware}
base_state = state_schema if state_schema is not None else AgentState
state_schemas.add(base_state)

resolved_state_schema = _resolve_schema(state_schemas, "StateSchema", None)
```

**What this creates:**
The base `AgentState` schema is a TypedDict with:
```python
class AgentState(TypedDict):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    jump_to: NotRequired[JumpTo | None]
    structured_response: NotRequired[ResponseT]
```

- `messages`: The conversation history (required field)
- `jump_to`: Control flow directive for jumping between nodes (optional)
- `structured_response`: Parsed structured output (optional)

The `add_messages` annotation is a reducer function that merges new messages into the list.

### Phase 5: StateGraph Construction (lines 893-901)

```python
graph: StateGraph = StateGraph(
    state_schema=resolved_state_schema,
    input_schema=input_schema,
    output_schema=output_schema,
    context_schema=context_schema,
)
```

**What is StateGraph?**
- A state machine from LangGraph that orchestrates the agent loop
- Manages state transitions between nodes
- Handles message passing and state updates
- Supports conditional routing based on state

### Phase 6: Model Node Creation (lines 1151-1234)

Two functions are created (sync and async versions):

```python
def model_node(state, runtime):
    # Extract messages from state
    messages = state["messages"]

    # Create ModelRequest
    request = ModelRequest(
        model=model,
        messages=messages,
        system_message=system_message,
        tools=available_tools,
        tool_choice=tool_choice,
        response_format=response_format,
        state=state,
        runtime=runtime,
    )

    # Execute model (with middleware wrapping)
    response = _execute_model(request)

    # Return ModelResponse
    return {
        "messages": response.result,
        "structured_response": response.structured_response
    }
```

**Key operations:**
1. Prepends system message to conversation
2. Binds tools to model: `model.bind_tools([get_weather])`
3. Calls `model.invoke(messages)`
4. Returns AI response (potentially with tool calls)

### Phase 7: Graph Assembly (lines 1324-1522)

**Nodes added to graph:**
1. **START**: Entry point (implicit)
2. **"model"**: The model_node function
3. **"tools"**: The tool_node for executing tools
4. **END**: Exit point (implicit)

**Edges added:**
```python
# START -> model
graph.add_edge(START, "model")

# model -> conditional routing
graph.add_conditional_edges(
    "model",
    _route_after_model,  # Routing function
    {
        "tools": "tools",  # If tool calls exist
        END: END,          # If no tool calls
    }
)

# tools -> model (loop back)
graph.add_edge("tools", "model")
```

**The routing function** (lines 1556-1609):
```python
def _route_after_model(state):
    messages = state["messages"]
    last_message = messages[-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"  # Go to tools node
    else:
        return END  # Go to END
```

**Visual representation:**
```
START → model → [has tool_calls?]
                    ↓ yes        ↓ no
                  tools         END
                    ↓
                  model (loop)
```

### Phase 8: Graph Compilation and Return (lines 1514-1522)

```python
return graph.compile(
    checkpointer=checkpointer,
    store=store,
    interrupt_before=interrupt_before,
    interrupt_after=interrupt_after,
    debug=debug,
    name=name,
    cache=cache,
).with_config(config)
```

**What is returned:**
- A `CompiledStateGraph` object (subclass of `Pregel`)
- This is the execution engine that runs the state machine
- It has methods: `invoke()`, `stream()`, `ainvoke()`, `astream()`

## Part 2: The `agent.invoke()` Call

### Execution Entry Point

**File**: `/root/miniconda3/lib/python3.13/site-packages/langgraph/pregel/main.py`
**Lines**: 3024-3110

```python
def invoke(self, input, config=None, **kwargs):
    # Internally calls self.stream()
    for chunk in self.stream(input, config, **kwargs):
        pass  # Collect all chunks

    # Return final state
    return self._state
```

### The Graph Execution Loop

When you call:
```python
agent.invoke({"messages": [{"role": "user", "content": "what is the weather in sf"}]})
```

**Initial state:**
```python
{
    "messages": [
        HumanMessage(content="what is the weather in sf", id="...")
    ]
}
```

### Iteration 1: First Model Call

**Step 1: START → model node**

The model_node function executes:

1. **Prepend system message:**
   ```python
   messages = [
       SystemMessage(content="You are a helpful assistant"),
       HumanMessage(content="what is the weather in sf")
   ]
   ```

2. **Bind tools to model:**
   ```python
   model_with_tools = model.bind_tools([
       {
           "type": "function",
           "function": {
               "name": "get_weather",
               "description": "Get weather for a given city.",
               "parameters": {
                   "type": "object",
                   "properties": {"city": {"type": "string"}},
                   "required": ["city"]
               }
           }
       }
   ])
   ```

3. **Call model:**
   ```python
   response = model_with_tools.invoke(messages)
   ```

4. **Model returns AIMessage with tool call:**
   ```python
   AIMessage(
       content="I'll check the weather in San Francisco for you.",
       tool_calls=[
           {
               "name": "get_weather",
               "args": {"city": "San Francisco"},
               "id": "call_00_Ozngw8JhkyqIqdr8cyS28Vqj",
               "type": "tool_call"
           }
       ],
       id="lc_run--019c2b8d-e422-7ca0-b7b3-6f68f0e5caae-0"
   )
   ```

5. **Update state:**
   ```python
   state["messages"].append(ai_message)
   ```

**Step 2: model → tools (conditional routing)**

The routing function detects `tool_calls` in the AIMessage and routes to the tools node.

**Step 3: tools node execution**

The ToolNode executes:

1. **Extract tool calls from last message:**
   ```python
   tool_calls = state["messages"][-1].tool_calls
   # [{"name": "get_weather", "args": {"city": "San Francisco"}, ...}]
   ```

2. **Execute tool function:**
   ```python
   result = get_weather(city="San Francisco")
   # Returns: "It's always sunny in San Francisco!"
   ```

3. **Create ToolMessage:**
   ```python
   tool_message = ToolMessage(
       content="It's always sunny in San Francisco!",
       name="get_weather",
       tool_call_id="call_00_Ozngw8JhkyqIqdr8cyS28Vqj"
   )
   ```

4. **Update state:**
   ```python
   state["messages"].append(tool_message)
   ```

**Current state after tools node:**
```python
{
    "messages": [
        HumanMessage(content="what is the weather in sf"),
        AIMessage(content="I'll check...", tool_calls=[...]),
        ToolMessage(content="It's always sunny in San Francisco!")
    ]
}
```

### Iteration 2: Second Model Call

**Step 4: tools → model (loop back)**

The model_node executes again with updated messages:

1. **Prepend system message:**
   ```python
   messages = [
       SystemMessage(content="You are a helpful assistant"),
       HumanMessage(content="what is the weather in sf"),
       AIMessage(content="I'll check...", tool_calls=[...]),
       ToolMessage(content="It's always sunny in San Francisco!")
   ]
   ```

2. **Call model with tool results:**
   ```python
   response = model_with_tools.invoke(messages)
   ```

3. **Model generates final response:**
   ```python
   AIMessage(
       content="According to the weather information, it's always sunny in San Francisco!",
       tool_calls=[],  # No more tool calls
       id="lc_run--019c2b8d-eeaa-7330-bb44-fb10e2d73127-0"
   )
   ```

4. **Update state:**
   ```python
   state["messages"].append(ai_message)
   ```

**Step 5: model → END (conditional routing)**

The routing function detects no `tool_calls` and routes to END.

### Final Return Value

```python
{
    "messages": [
        HumanMessage(content="what is the weather in sf", id="..."),
        AIMessage(content="I'll check the weather in San Francisco for you.", tool_calls=[...], id="..."),
        ToolMessage(content="It's always sunny in San Francisco!", name="get_weather", id="..."),
        AIMessage(content="According to the weather information, it's always sunny in San Francisco!", id="...")
    ]
}
```

## Key Internal Components

### 1. ModelRequest (middleware/types.py:87-263)

A dataclass that encapsulates all information needed for a model call:

```python
@dataclass
class ModelRequest:
    model: BaseChatModel
    messages: list[BaseMessage]
    system_message: SystemMessage | None
    tools: list[BaseTool]
    tool_choice: str | dict | None
    response_format: dict | None
    state: dict
    runtime: RunnableConfig
```

### 2. ModelResponse (middleware/types.py:266-278)

The result from a model call:

```python
@dataclass
class ModelResponse:
    result: list[BaseMessage]  # New messages from model
    structured_response: Any = None  # Parsed structured output
```

### 3. ToolNode

Handles tool execution:
- Stores tools in `tools_by_name` dictionary
- Executes multiple tool calls in parallel
- Wraps execution with middleware
- Returns ToolMessage objects

### 4. Pregel Execution Engine

The compiled graph uses Pregel (from LangGraph) which:
- Manages state transitions
- Handles streaming execution
- Supports checkpointing for persistence
- Enables time-travel debugging
- Provides async execution

## Summary

### What `create_agent()` does:

1. **Processes inputs**: Converts system prompt to SystemMessage, wraps tools
2. **Creates nodes**: model_node (calls LLM), tool_node (executes tools)
3. **Builds graph**: Assembles StateGraph with conditional routing
4. **Compiles**: Returns CompiledStateGraph (Pregel executor)

### What `agent.invoke()` does:

1. **Initializes state**: With your input messages
2. **Executes graph**: Streams through nodes following edges
3. **Agent loop**: model → tools → model → ... until no tool calls
4. **Returns state**: Final dictionary with all messages

### The Agent Loop Pattern:

```
User Input
    ↓
Model (with tools bound)
    ↓
[Has tool calls?]
    ↓ yes
Execute Tools
    ↓
Model (with tool results)
    ↓
[Has tool calls?]
    ↓ no
Final Response
```

This architecture enables:
- **Autonomous tool use**: Model decides when to call tools
- **Multi-step reasoning**: Can call tools multiple times
- **Parallel execution**: Multiple tools can run simultaneously
- **Streaming support**: Can stream intermediate results
- **State persistence**: Can checkpoint and resume execution

## Verification

To verify this understanding, you can:

1. **Add debug logging** to see each step:
   ```python
   agent = create_agent(model, tools, system_prompt, debug=True)
   ```

2. **Use streaming** to see intermediate steps:
   ```python
   for chunk in agent.stream({"messages": [...]}):
       print(chunk)
   ```

3. **Inspect the graph structure**:
   ```python
   print(agent.get_graph().draw_ascii())
   ```

4. **Read source code** at the locations mentioned above
