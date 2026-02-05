# LangChain Agent Architecture: A Complete Guide

> **From Concept to Code: Understanding `create_agent()` at Every Level**

---

## Navigation Guide

### Choose Your Path

**🎯 Beginners** → Start with [Understanding Agents 101](#understanding-agents-101)
**🏗️ Architects** → Jump to [C4 Architecture Overview](#c4-architecture-overview)
**👨‍💻 Developers** → See [Implementation Deep Dive](#implementation-deep-dive)
**🐛 Debuggers** → Check [Runtime Behavior & Troubleshooting](#runtime-behavior--troubleshooting)

### Document Structure

```
Layer 1: Executive Summary (1 page)
Layer 2: Conceptual Architecture (for beginners)
Layer 3: Logical Architecture (for developers)
Layer 4: Physical Architecture (implementation details)
Layer 5: Runtime Behavior (debugging & troubleshooting)
```

### Quick Reference

| Topic | Section | Diagrams |
|-------|---------|----------|
| What is an Agent? | [Agents 101](#understanding-agents-101) | Use Case, Simple Flow |
| System Architecture | [C4 Overview](#c4-architecture-overview) | Context, Container, Component, Class |
| Agent Lifecycle | [Lifecycle](#the-agent-lifecycle) | State Machine, Activity |
| create_agent() | [Deep Dive](#deep-dive-create_agent) | Sequence, Component, Data Flow |
| agent.invoke() | [Deep Dive](#deep-dive-agentinvoke) | Sequence, State Transition, Message Flow |
| Design Patterns | [Patterns](#design-patterns-used) | Pattern Diagrams |
| Troubleshooting | [Debug Guide](#troubleshooting-guide) | Error Flows, Debug Sequences |

---

## Executive Summary

### What is This Document?

This guide explains the **LangChain Agent architecture** created by `create_agent()`, providing multiple levels of abstraction from high-level concepts to implementation details.

### Key Architectural Decisions

1. **State Machine Pattern**: Agent execution modeled as a graph with nodes and edges
2. **Autonomous Tool Use**: LLM decides when and how to use tools
3. **Message-Based Communication**: All interactions represented as message objects
4. **Streaming Execution**: Built on Pregel engine for efficient streaming
5. **Checkpointing Support**: State can be persisted and resumed

### Technology Stack

- **LangChain**: Agent factory and tool abstractions
- **LangGraph**: StateGraph and Pregel execution engine
- **ChatOpenAI**: LLM interface (supports DeepSeek, OpenAI, etc.)
- **Python 3.13**: Type hints, dataclasses, async support

### High-Level System Context

```mermaid
graph TB
    User[👤 Developer]
    Agent[🤖 LangChain Agent System]
    LLM[🧠 LLM API<br/>DeepSeek/OpenAI]
    Tools[🔧 External Tools<br/>get_weather, etc.]

    User -->|"create_agent()<br/>invoke()"| Agent
    Agent -->|"API calls with<br/>tool definitions"| LLM
    LLM -->|"responses with<br/>tool_calls"| Agent
    Agent -->|"execute tools"| Tools
    Tools -->|"results"| Agent
    Agent -->|"final response"| User

    style Agent fill:#90EE90
    style LLM fill:#FFD700
    style Tools fill:#FFA500
    style User fill:#87CEEB
```

### Design Patterns Used

- **State Machine**: Graph-based execution flow
- **Strategy**: Dynamic tool selection by LLM
- **Chain of Responsibility**: Middleware pipeline
- **Observer**: Streaming updates

---

## Understanding Agents 101

### What is an AI Agent?

**Simple Definition**: An AI agent is a program that can autonomously decide which tools to use to accomplish a task.

**Analogy**: Think of an agent as a smart assistant with a toolbox:
- You give it a task: "What's the weather in San Francisco?"
- It thinks: "I need to use the weather tool"
- It uses the tool: Calls `get_weather("San Francisco")`
- It responds: "It's sunny in San Francisco!"

### Agent vs. Simple LLM Call

| Aspect | Simple LLM Call | AI Agent |
|--------|----------------|----------|
| **Tools** | No tool access | Can use multiple tools |
| **Autonomy** | Single response | Multi-step reasoning |
| **Decision Making** | None | Decides which tools to use |
| **Iterations** | One-shot | Loops until task complete |
| **Use Case** | Simple Q&A | Complex tasks requiring tools |

### Why Do We Need Agents?

**Problem**: LLMs alone cannot:
- Access real-time data (weather, stock prices)
- Perform calculations
- Interact with external systems (databases, APIs)
- Execute code or commands

**Solution**: Agents bridge the gap by:
1. Giving LLMs access to tools
2. Letting LLMs decide when to use tools
3. Looping until the task is complete

### Use Case Diagram

```mermaid
graph TB
    Dev[👤 Developer]
    Agent[🤖 Agent System]
    LLM[🧠 LLM]
    Tools[🔧 Tools]

    Dev -->|Create Agent| Agent
    Dev -->|Invoke Agent| Agent
    Agent -->|Call with Tools| LLM
    LLM -->|Request Tool| Agent
    Agent -->|Execute| Tools
    Tools -->|Return Result| Agent
    Agent -->|Call with Results| LLM
    LLM -->|Final Response| Agent
    Agent -->|Return State| Dev

    style Agent fill:#90EE90
    style LLM fill:#FFD700
    style Tools fill:#FFA500
    style Dev fill:#87CEEB
```

### Real-World Example: Weather Agent

**Task**: "What's the weather in San Francisco?"

**Without Agent** (fails):
```
User: What's the weather in San Francisco?
LLM: I don't have access to real-time weather data.
```

**With Agent** (succeeds):
```
User: What's the weather in San Francisco?
Agent: [Thinks: I need weather data]
Agent: [Calls get_weather("San Francisco")]
Tool: "It's sunny, 72°F"
Agent: [Thinks: I have the data now]
Agent: "The weather in San Francisco is sunny with a temperature of 72°F!"
```

### When to Use Agents

```mermaid
graph TD
    Start[Need to solve a task?]
    Start --> Q1{Requires<br/>external data?}
    Q1 -->|No| Q2{Complex<br/>reasoning?}
    Q1 -->|Yes| UseAgent[✅ Use Agent]
    Q2 -->|No| SimpleLLM[Use Simple LLM]
    Q2 -->|Yes| Q3{Multiple<br/>steps?}
    Q3 -->|Yes| UseAgent
    Q3 -->|No| SimpleLLM

    style UseAgent fill:#90EE90
    style SimpleLLM fill:#FFD700
```

**Use Agents When**:
- Need to access external APIs or databases
- Task requires multiple steps
- Need to perform calculations
- Want autonomous tool selection

**Use Simple LLM When**:
- Pure text generation
- Single-shot Q&A
- No external data needed
- Simple reasoning tasks

---

## C4 Architecture Overview

The C4 model provides four levels of architectural abstraction, from system context to code details.

### Level 1: System Context

**Purpose**: Show how the agent system fits into the broader ecosystem.

```mermaid
graph TB
    subgraph External
        User[👤 Developer]
        LLM[🧠 LLM API<br/>DeepSeek/OpenAI/etc.]
        Tools[🔧 External Tools<br/>Weather API<br/>Database<br/>Calculator]
    end

    subgraph "LangChain Agent System"
        Agent[🤖 Agent<br/>CompiledStateGraph]
    end

    User -->|"create_agent(model, tools, prompt)"| Agent
    User -->|"agent.invoke(messages)"| Agent
    Agent -->|"HTTP: Chat Completion<br/>with tool definitions"| LLM
    LLM -->|"Response with<br/>tool_calls or text"| Agent
    Agent -->|"Execute tool functions"| Tools
    Tools -->|"Return results"| Agent
    Agent -->|"Final state with<br/>message history"| User

    style Agent fill:#90EE90
    style LLM fill:#FFD700
    style Tools fill:#FFA500
    style User fill:#87CEEB
```

**Key Interactions**:
1. Developer creates agent with model, tools, and system prompt
2. Developer invokes agent with user messages
3. Agent calls LLM with tool definitions
4. LLM returns responses (with or without tool calls)
5. Agent executes tools when requested
6. Agent returns final state to developer

### Level 2: Container Diagram

**Purpose**: Show the major containers (components) within the agent system.

```mermaid
graph TB
    subgraph "LangChain Agent System"
        Factory[📦 Agent Factory<br/>create_agent]
        Graph[🔄 StateGraph<br/>State Machine]
        Pregel[⚙️ Pregel Engine<br/>Execution Runtime]
        ModelNode[🧠 Model Node<br/>LLM Calls]
        ToolNode[🔧 Tool Node<br/>Tool Execution]
        State[💾 Agent State<br/>Message History]
    end

    Factory -->|Creates| Graph
    Graph -->|Compiles to| Pregel
    Pregel -->|Executes| ModelNode
    Pregel -->|Executes| ToolNode
    ModelNode -->|Updates| State
    ToolNode -->|Updates| State
    Pregel -->|Reads| State

    style Factory fill:#87CEEB
    style Graph fill:#90EE90
    style Pregel fill:#90EE90
    style ModelNode fill:#FFD700
    style ToolNode fill:#FFA500
    style State fill:#DDA0DD
```

**Container Responsibilities**:

| Container | Responsibility | Technology |
|-----------|---------------|------------|
| **Agent Factory** | Creates and configures agent | `create_agent()` function |
| **StateGraph** | Defines state machine structure | LangGraph StateGraph |
| **Pregel Engine** | Executes graph, manages streaming | LangGraph Pregel |
| **Model Node** | Calls LLM with tools bound | ChatOpenAI + bind_tools |
| **Tool Node** | Executes tool functions | ToolNode class |
| **Agent State** | Stores message history | TypedDict with add_messages |

### Level 3: Component Diagram

**Purpose**: Show detailed components within `create_agent()` and their interactions.

```mermaid
graph TB
    subgraph "create_agent() Factory"
        CF[create_agent<br/>Entry Point]
        MI[Model<br/>Initialization]
        SP[System Prompt<br/>Processing]
        TS[Tool Setup]
        SS[State Schema<br/>Resolution]
        SG[StateGraph<br/>Construction]
        MN[Model Node<br/>Creation]
        TN[Tool Node<br/>Creation]
        GA[Graph Assembly<br/>Add Nodes & Edges]
        GC[Graph<br/>Compilation]
    end

    CF --> MI
    CF --> SP
    CF --> TS
    CF --> SS
    SS --> SG
    CF --> MN
    CF --> TN
    SG --> GA
    GA --> GC

    subgraph "Output"
        CSG[CompiledStateGraph<br/>Pregel Engine]
    end

    GC --> CSG

    subgraph "Dependencies"
        LLM[ChatOpenAI<br/>Model]
        Tools[BaseTool<br/>List]
        Prompt[System<br/>Prompt String]
    end

    MI -.uses.-> LLM
    TS -.uses.-> Tools
    SP -.uses.-> Prompt

    style CF fill:#87CEEB
    style CSG fill:#90EE90
    style MN fill:#FFD700
    style TN fill:#FFA500
```

**Component Flow**:
1. **Model Initialization**: Converts string to ChatOpenAI or uses provided model
2. **System Prompt Processing**: Converts string to SystemMessage object
3. **Tool Setup**: Wraps functions as BaseTool instances, creates ToolNode
4. **State Schema Resolution**: Defines AgentState TypedDict structure
5. **StateGraph Construction**: Creates empty state machine
6. **Model Node Creation**: Defines function that calls LLM with tools
7. **Tool Node Creation**: Defines function that executes tools
8. **Graph Assembly**: Adds nodes and edges with conditional routing
9. **Graph Compilation**: Compiles to Pregel execution engine

### Level 4: Class Diagram

**Purpose**: Show key classes and their relationships.

```mermaid
classDiagram
    class AgentState {
        +list~AnyMessage~ messages
        +JumpTo? jump_to
        +ResponseT? structured_response
    }

    class ModelRequest {
        +BaseChatModel model
        +list~BaseMessage~ messages
        +SystemMessage? system_message
        +list~BaseTool~ tools
        +str? tool_choice
        +dict? response_format
        +dict state
        +RunnableConfig runtime
    }

    class ModelResponse {
        +list~BaseMessage~ result
        +Any? structured_response
    }

    class BaseMessage {
        +str content
        +str id
        +dict additional_kwargs
    }

    class HumanMessage {
        +str content
    }

    class AIMessage {
        +str content
        +list~ToolCall~ tool_calls
    }

    class ToolMessage {
        +str content
        +str name
        +str tool_call_id
    }

    class SystemMessage {
        +str content
    }

    class CompiledStateGraph {
        +invoke(input, config)
        +stream(input, config)
        +ainvoke(input, config)
        +astream(input, config)
    }

    class ToolNode {
        +dict tools_by_name
        +__call__(state)
    }

    BaseMessage <|-- HumanMessage
    BaseMessage <|-- AIMessage
    BaseMessage <|-- ToolMessage
    BaseMessage <|-- SystemMessage
    AgentState --> BaseMessage
    ModelRequest --> BaseMessage
    ModelResponse --> BaseMessage
    CompiledStateGraph --> AgentState
    ToolNode --> AgentState
```

**Key Classes**:

- **AgentState**: TypedDict holding conversation state
- **ModelRequest**: Input to model node (messages + tools)
- **ModelResponse**: Output from model node (new messages)
- **Message Types**: HumanMessage, AIMessage, ToolMessage, SystemMessage
- **CompiledStateGraph**: Executable agent (Pregel engine)
- **ToolNode**: Tool execution handler

---

## The Agent Lifecycle

### Overview

An agent goes through three phases:
1. **Birth**: `create_agent()` constructs the state machine
2. **Life**: `agent.invoke()` executes the agent loop
3. **Death**: Final state is returned, execution completes

### State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> START
    START --> ModelNode: Initialize with<br/>user messages
    ModelNode --> CheckToolCalls: AI Response
    CheckToolCalls --> ToolNode: Has tool_calls
    CheckToolCalls --> END: No tool_calls
    ToolNode --> ModelNode: Tool results<br/>added to state
    END --> [*]: Return final state

    note right of ModelNode
        - Prepend system message
        - Bind tools to model
        - Call LLM
        - Return AIMessage
    end note

    note right of ToolNode
        - Extract tool_calls
        - Execute in parallel
        - Return ToolMessages
    end note

    note right of CheckToolCalls
        Routing Logic:
        if last_message.tool_calls:
            goto ToolNode
        else:
            goto END
    end note
```

**State Transitions**:

| From | To | Condition |
|------|-----|-----------|
| START | ModelNode | Always (entry point) |
| ModelNode | CheckToolCalls | Always (after LLM call) |
| CheckToolCalls | ToolNode | `last_message.tool_calls` exists |
| CheckToolCalls | END | No tool calls |
| ToolNode | ModelNode | Always (loop back) |
| END | [*] | Always (exit) |

### Activity Diagram: Complete Lifecycle

```mermaid
graph TD
    Start([Developer calls<br/>create_agent]) --> Init[Initialize Model]
    Init --> Prompt[Process System Prompt]
    Prompt --> Tools[Setup Tools]
    Tools --> Schema[Resolve State Schema]
    Schema --> BuildGraph[Build StateGraph]
    BuildGraph --> AddNodes[Add model & tool nodes]
    AddNodes --> AddEdges[Add edges with routing]
    AddEdges --> Compile[Compile to Pregel]
    Compile --> AgentReady[Agent Ready]

    AgentReady --> Invoke([Developer calls<br/>agent.invoke])
    Invoke --> InitState[Initialize State<br/>with user messages]
    InitState --> ExecModel[Execute Model Node]
    ExecModel --> LLMCall[Call LLM with tools]
    LLMCall --> CheckTools{Has<br/>tool_calls?}
    CheckTools -->|Yes| ExecTools[Execute Tool Node]
    ExecTools --> ToolResults[Get tool results]
    ToolResults --> UpdateState1[Update state with<br/>ToolMessages]
    UpdateState1 --> ExecModel
    CheckTools -->|No| FinalState[Final State Ready]
    FinalState --> Return([Return state<br/>to developer])

    style AgentReady fill:#90EE90
    style Return fill:#90EE90
    style ExecModel fill:#FFD700
    style ExecTools fill:#FFA500
```

### Lifecycle Phases Explained

#### Phase 1: Birth (create_agent)

**Duration**: Milliseconds (one-time setup)

**What Happens**:
1. Model is initialized or validated
2. System prompt converted to SystemMessage
3. Tools wrapped as BaseTool instances
4. State schema defined (AgentState TypedDict)
5. StateGraph constructed with nodes and edges
6. Graph compiled to Pregel execution engine

**Output**: `CompiledStateGraph` object (the agent)

#### Phase 2: Life (agent.invoke)

**Duration**: Seconds to minutes (depends on LLM and tools)

**What Happens**:
1. State initialized with user messages
2. **Loop begins**:
   - Model node calls LLM with tools bound
   - If LLM requests tools: execute tools, loop back
   - If LLM provides final answer: exit loop
3. State accumulates all messages (conversation history)

**Output**: Final state dictionary with complete message history

#### Phase 3: Death (return)

**Duration**: Instant

**What Happens**:
1. Final state returned to developer
2. Execution context cleaned up
3. Agent object remains reusable for next invocation

**Output**: Dictionary with `messages` key containing full conversation

---

## Deep Dive: create_agent()

### Source Code Location

**File**: `/root/miniconda3/lib/python3.13/site-packages/langchain/agents/factory.py`
**Lines**: 569-1522

### Function Signature

```python
def create_agent(
    model: BaseChatModel | str,
    tools: Sequence[BaseTool | Callable] | None = None,
    system_prompt: str | SystemMessage | None = None,
    *,
    state_schema: type | None = None,
    middleware: Sequence[Middleware] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    interrupt_before: list[str] | None = None,
    interrupt_after: list[str] | None = None,
    debug: bool = False,
    name: str | None = None,
    cache: bool = True,
    config: RunnableConfig | None = None,
    # ... more parameters
) -> CompiledStateGraph:
    """Create an agent that can use tools."""
```

### Sequence Diagram: create_agent() Initialization

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant CA as create_agent()
    participant MI as Model Init
    participant TS as Tool Setup
    participant SG as StateGraph
    participant MN as Model Node
    participant TN as Tool Node
    participant GC as Graph Compiler

    Dev->>CA: create_agent(model, tools, prompt)
    CA->>MI: Initialize/validate model
    MI-->>CA: ChatOpenAI instance
    CA->>CA: Convert prompt to SystemMessage
    CA->>TS: Wrap tools as BaseTool
    TS-->>CA: List[BaseTool]
    CA->>TN: Create ToolNode(tools)
    TN-->>CA: ToolNode instance
    CA->>CA: Resolve state schema (AgentState)
    CA->>SG: StateGraph(state_schema)
    SG-->>CA: Empty graph
    CA->>MN: Create model_node function
    MN-->>CA: Callable
    CA->>CA: Add nodes: START, model, tools, END
    CA->>CA: Add edges with routing
    CA->>GC: graph.compile()
    GC-->>CA: CompiledStateGraph (Pregel)
    CA-->>Dev: Agent ready to invoke

    Note over CA,GC: 8 phases executed in sequence
```

### Phase-by-Phase Breakdown

#### Phase 1: Model Initialization (lines 716-717)

```python
if isinstance(model, str):
    model = init_chat_model(model)
```

**Purpose**: Ensure we have a `BaseChatModel` instance.

**What Happens**:
- If `model` is a string (e.g., `"gpt-4"`), initialize it via `init_chat_model()`
- If `model` is already a `ChatOpenAI` instance, use it as-is

**In weather_agent02.py**:
```python
model = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    model="deepseek-chat",
    timeout=20,
    max_retries=0,
)
# This is passed directly, so no initialization needed
```

#### Phase 2: System Prompt Processing (lines 719-725)

```python
system_message: SystemMessage | None = None
if system_prompt is not None:
    if isinstance(system_prompt, SystemMessage):
        system_message = system_prompt
    else:
        system_message = SystemMessage(content=system_prompt)
```

**Purpose**: Convert system prompt to `SystemMessage` object.

**What Happens**:
- If `system_prompt` is a string, wrap it in `SystemMessage`
- If already a `SystemMessage`, use it directly
- This message will be prepended to every LLM call

**In weather_agent02.py**:
```python
system_prompt = "You are a helpful assistant"
# Becomes:
SystemMessage(
    content="You are a helpful assistant",
    additional_kwargs={},
    response_metadata={}
)
```

#### Phase 3: Tool Setup and ToolNode Creation (lines 727-823)

**Step 3a: Tool Collection**

```python
if tools is None:
    tools = []

available_tools: list[BaseTool] = []
for tool in tools:
    if callable(tool) and not isinstance(tool, BaseTool):
        # Wrap function as BaseTool
        available_tools.append(tool)
    else:
        available_tools.append(tool)
```

**Purpose**: Convert tool functions to `BaseTool` instances.

**What Happens**:
- Functions decorated with `@tool` are already `BaseTool` instances
- Plain functions are wrapped automatically
- Each tool gets a name, description, and parameter schema

**In weather_agent02.py**:
```python
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

# Becomes BaseTool with:
# - name: "get_weather"
# - description: "Get weather for a given city."
# - args_schema: {"city": {"type": "string"}}
```

**Step 3b: ToolNode Creation** (lines 796-814)

```python
tool_node = ToolNode(
    tools=available_tools,
    wrap_tool_call=wrap_tool_call_wrapper,
    awrap_tool_call=awrap_tool_call_wrapper,
)
```

**Purpose**: Create a node that executes tool calls.

**ToolNode Responsibilities**:
- Store tools in `tools_by_name` dictionary: `{"get_weather": <BaseTool>}`
- Extract `tool_calls` from last AIMessage
- Execute tools in parallel (if multiple calls)
- Return `ToolMessage` objects with results
- Handle errors and wrap with middleware

#### Phase 4: State Schema Resolution (lines 884-891)

```python
state_schemas: set[type] = {m.state_schema for m in middleware}
base_state = state_schema if state_schema is not None else AgentState
state_schemas.add(base_state)

resolved_state_schema = _resolve_schema(state_schemas, "StateSchema", None)
```

**Purpose**: Define the structure of the agent's state.

**What Happens**:
- Start with base `AgentState` TypedDict
- Merge in any middleware state schemas
- Resolve conflicts and create final schema

**AgentState Structure**:
```python
class AgentState(TypedDict):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    jump_to: NotRequired[JumpTo | None]
    structured_response: NotRequired[ResponseT]
```

**Key Fields**:
- `messages`: Conversation history (required)
  - Annotated with `add_messages` reducer (merges new messages)
- `jump_to`: Control flow directive (optional)
- `structured_response`: Parsed structured output (optional)

#### Phase 5: StateGraph Construction (lines 893-901)

```python
graph: StateGraph = StateGraph(
    state_schema=resolved_state_schema,
    input_schema=input_schema,
    output_schema=output_schema,
    context_schema=context_schema,
)
```

**Purpose**: Create an empty state machine.

**StateGraph Capabilities**:
- Manages state transitions between nodes
- Handles message passing and state updates
- Supports conditional routing based on state
- Enables streaming execution
- Provides checkpointing for persistence

#### Phase 6: Model Node Creation (lines 1151-1234)

**Purpose**: Create a function that calls the LLM with tools bound.

**Simplified Implementation**:
```python
def model_node(state: AgentState, runtime: RunnableConfig):
    # Extract messages from state
    messages = state["messages"]

    # Prepend system message if provided
    if system_message:
        messages = [system_message] + messages

    # Bind tools to model
    model_with_tools = model.bind_tools(available_tools)

    # Create ModelRequest (for middleware)
    request = ModelRequest(
        model=model_with_tools,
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
        "messages": response.result,  # New AIMessage
        "structured_response": response.structured_response
    }
```

**Key Operations**:
1. **Prepend system message**: Ensures LLM sees instructions
2. **Bind tools**: Adds tool definitions to LLM call
3. **Call LLM**: `model.invoke(messages)`
4. **Return AIMessage**: May contain `tool_calls` or final text

#### Phase 7: Graph Assembly (lines 1324-1522)

**Purpose**: Connect nodes with edges to form the agent loop.

**Nodes Added**:
```python
graph.add_node("model", model_node)
graph.add_node("tools", tool_node)
```

**Edges Added**:
```python
# START -> model (entry point)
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

**Routing Function**:
```python
def _route_after_model(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"  # Go to tools node
    else:
        return END  # Go to END
```

**Graph Structure**:
```
START → model → [has tool_calls?]
                    ↓ yes        ↓ no
                  tools         END
                    ↓
                  model (loop)
```

#### Phase 8: Graph Compilation and Return (lines 1514-1522)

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

**Purpose**: Compile StateGraph into executable Pregel engine.

**What is Returned**:
- `CompiledStateGraph` object (subclass of `Pregel`)
- This is the execution engine that runs the state machine
- Has methods: `invoke()`, `stream()`, `ainvoke()`, `astream()`

**Compilation Process**:
1. Validate graph structure (no cycles except intentional loops)
2. Create Pregel execution plan
3. Set up checkpointing (if provided)
4. Configure debugging (if enabled)
5. Return executable agent

### Component Interaction Diagram

```mermaid
graph TB
    subgraph "create_agent() Execution"
        Input[Input Parameters]
        Input --> P1[Phase 1:<br/>Model Init]
        Input --> P2[Phase 2:<br/>Prompt Processing]
        Input --> P3[Phase 3:<br/>Tool Setup]
        P1 --> P4[Phase 4:<br/>State Schema]
        P2 --> P4
        P3 --> P4
        P4 --> P5[Phase 5:<br/>StateGraph]
        P5 --> P6[Phase 6:<br/>Model Node]
        P5 --> P7[Phase 7:<br/>Graph Assembly]
        P6 --> P7
        P3 --> P7
        P7 --> P8[Phase 8:<br/>Compilation]
        P8 --> Output[CompiledStateGraph]
    end

    style Input fill:#87CEEB
    style Output fill:#90EE90
    style P6 fill:#FFD700
    style P3 fill:#FFA500
```

### Data Flow Diagram

```mermaid
graph LR
    subgraph Inputs
        M[Model:<br/>ChatOpenAI]
        T[Tools:<br/>List of functions]
        SP[System Prompt:<br/>String]
    end

    subgraph Processing
        M --> MI[Model Instance]
        SP --> SM[SystemMessage]
        T --> BT[List of BaseTool]
        BT --> TN[ToolNode]
        MI --> MN[Model Node Function]
        SM --> MN
        BT --> MN
        MN --> SG[StateGraph]
        TN --> SG
    end

    subgraph Output
        SG --> CSG[CompiledStateGraph<br/>Pregel Engine]
    end

    style M fill:#FFD700
    style T fill:#FFA500
    style SP fill:#87CEEB
    style CSG fill:#90EE90
```

---

## Deep Dive: agent.invoke()

### Source Code Location

**File**: `/root/miniconda3/lib/python3.13/site-packages/langgraph/pregel/main.py`
**Lines**: 3024-3110

### Function Signature

```python
def invoke(
    self,
    input: dict,
    config: RunnableConfig | None = None,
    **kwargs
) -> dict:
    """Execute the agent with the given input."""
```

### Execution Entry Point

```python
def invoke(self, input, config=None, **kwargs):
    # Internally calls self.stream()
    for chunk in self.stream(input, config, **kwargs):
        pass  # Collect all chunks

    # Return final state
    return self._state
```

**Key Insight**: `invoke()` is just a wrapper around `stream()` that collects all chunks and returns the final state.

### Sequence Diagram: agent.invoke() with Tool Call

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant A as Agent (Pregel)
    participant M as Model Node
    participant L as LLM (DeepSeek)
    participant T as Tool Node
    participant W as get_weather()

    Dev->>A: invoke({"messages": [HumanMessage]})
    A->>A: Initialize state
    A->>M: Execute model_node
    M->>M: Prepend system message
    M->>L: invoke(messages + tools)
    Note over L: LLM decides to use tool
    L-->>M: AIMessage(tool_calls=[...])
    M->>A: Update state with AIMessage
    A->>A: Route: has tool_calls? → YES
    A->>T: Execute tool_node
    T->>T: Extract tool_calls
    T->>W: get_weather("San Francisco")
    W-->>T: "It's always sunny..."
    T->>T: Create ToolMessage
    T->>A: Update state with ToolMessage
    A->>A: Route: tools → model
    A->>M: Execute model_node again
    M->>M: Prepend system message
    M->>L: invoke(messages + tool_results)
    Note over L: LLM generates final response
    L-->>M: AIMessage(final response)
    M->>A: Update state with AIMessage
    A->>A: Route: has tool_calls? → NO
    A->>A: Route: model → END
    A-->>Dev: Return final state

    Note over Dev,W: Complete agent loop with tool execution
```

### The Graph Execution Loop

**Initial Call**:
```python
agent.invoke({
    "messages": [
        {"role": "user", "content": "what is the weather in sf"}
    ]
})
```

**Initial State**:
```python
{
    "messages": [
        HumanMessage(content="what is the weather in sf", id="...")
    ]
}
```

### Iteration 1: First Model Call

#### Step 1: START → model node

**Model Node Execution**:

1. **Extract messages from state**:
   ```python
   messages = state["messages"]
   # [HumanMessage(content="what is the weather in sf")]
   ```

2. **Prepend system message**:
   ```python
   messages = [
       SystemMessage(content="You are a helpful assistant"),
       HumanMessage(content="what is the weather in sf")
   ]
   ```

3. **Bind tools to model**:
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

4. **Call LLM**:
   ```python
   response = model_with_tools.invoke(messages)
   ```

5. **LLM returns AIMessage with tool call**:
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

6. **Update state**:
   ```python
   state["messages"].append(ai_message)
   ```

**State After Step 1**:
```python
{
    "messages": [
        HumanMessage(content="what is the weather in sf"),
        AIMessage(content="I'll check...", tool_calls=[...])
    ]
}
```

#### Step 2: model → tools (conditional routing)

**Routing Logic**:
```python
def _route_after_model(state):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"  # Route to tools node
    else:
        return END
```

**Result**: Routes to `tools` node because AIMessage has `tool_calls`.

#### Step 3: tools node execution

**Tool Node Execution**:

1. **Extract tool calls from last message**:
   ```python
   tool_calls = state["messages"][-1].tool_calls
   # [{"name": "get_weather", "args": {"city": "San Francisco"}, ...}]
   ```

2. **Look up tool by name**:
   ```python
   tool = tools_by_name["get_weather"]
   ```

3. **Execute tool function**:
   ```python
   result = get_weather(city="San Francisco")
   # Returns: "It's always sunny in San Francisco!"
   ```

4. **Create ToolMessage**:
   ```python
   tool_message = ToolMessage(
       content="It's always sunny in San Francisco!",
       name="get_weather",
       tool_call_id="call_00_Ozngw8JhkyqIqdr8cyS28Vqj"
   )
   ```

5. **Update state**:
   ```python
   state["messages"].append(tool_message)
   ```

**State After Step 3**:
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

#### Step 4: tools → model (loop back)

**Edge**: `graph.add_edge("tools", "model")` automatically routes back to model node.

**Model Node Execution (Second Time)**:

1. **Extract messages from state**:
   ```python
   messages = state["messages"]
   # [HumanMessage, AIMessage with tool_calls, ToolMessage]
   ```

2. **Prepend system message**:
   ```python
   messages = [
       SystemMessage(content="You are a helpful assistant"),
       HumanMessage(content="what is the weather in sf"),
       AIMessage(content="I'll check...", tool_calls=[...]),
       ToolMessage(content="It's always sunny in San Francisco!")
   ]
   ```

3. **Call LLM with tool results**:
   ```python
   response = model_with_tools.invoke(messages)
   ```

4. **LLM generates final response**:
   ```python
   AIMessage(
       content="According to the weather information, it's always sunny in San Francisco!",
       tool_calls=[],  # No more tool calls
       id="lc_run--019c2b8d-eeaa-7330-bb44-fb10e2d73127-0"
   )
   ```

5. **Update state**:
   ```python
   state["messages"].append(ai_message)
   ```

**State After Step 4**:
```python
{
    "messages": [
        HumanMessage(content="what is the weather in sf"),
        AIMessage(content="I'll check...", tool_calls=[...]),
        ToolMessage(content="It's always sunny in San Francisco!"),
        AIMessage(content="According to the weather information, it's always sunny in San Francisco!")
    ]
}
```

#### Step 5: model → END (conditional routing)

**Routing Logic**:
```python
last_message = state["messages"][-1]
# AIMessage with no tool_calls
if hasattr(last_message, "tool_calls") and last_message.tool_calls:
    return "tools"
else:
    return END  # Route to END
```

**Result**: Routes to `END` because AIMessage has no `tool_calls`.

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

### State Transition Diagram

```mermaid
stateDiagram-v2
    [*] --> State0: invoke() called
    State0: messages: [HumanMessage]
    State1: messages: [HumanMessage, AIMessage(tool_calls)]
    State2: messages: [..., ToolMessage]
    State3: messages: [..., AIMessage(final)]

    State0 --> State1: Model Node<br/>(LLM decides to use tool)
    State1 --> State2: Tool Node<br/>(Execute get_weather)
    State2 --> State3: Model Node<br/>(LLM generates final response)
    State3 --> [*]: Return state

    note right of State1
        Routing: has tool_calls → YES
        Next: Tool Node
    end note

    note right of State3
        Routing: has tool_calls → NO
        Next: END
    end note
```

### Message Flow Visualization

```mermaid
graph TD
    subgraph "Initial State"
        M1[HumanMessage:<br/>'what is the weather in sf']
    end

    subgraph "After Model Node 1"
        M1
        M2[AIMessage:<br/>'I'll check...'<br/>tool_calls: get_weather]
    end

    subgraph "After Tool Node"
        M1
        M2
        M3[ToolMessage:<br/>'It's always sunny...'<br/>tool_call_id: call_00_...]
    end

    subgraph "After Model Node 2"
        M1
        M2
        M3
        M4[AIMessage:<br/>'According to the weather...'<br/>tool_calls: empty]
    end

    M1 --> M2
    M2 --> M3
    M3 --> M4

    style M1 fill:#87CEEB
    style M2 fill:#FFD700
    style M3 fill:#FFA500
    style M4 fill:#90EE90
```

---

## Message Flow & State Management

### Message Types

LangChain uses four main message types:

```mermaid
classDiagram
    class BaseMessage {
        +str content
        +str id
        +dict additional_kwargs
        +dict response_metadata
    }

    class HumanMessage {
        +str content
        +str name?
    }

    class AIMessage {
        +str content
        +list~ToolCall~ tool_calls
        +dict response_metadata
    }

    class ToolMessage {
        +str content
        +str name
        +str tool_call_id
        +str status?
    }

    class SystemMessage {
        +str content
    }

    BaseMessage <|-- HumanMessage
    BaseMessage <|-- AIMessage
    BaseMessage <|-- ToolMessage
    BaseMessage <|-- SystemMessage
```

### Message Type Details

| Message Type | Purpose | Created By | Contains |
|--------------|---------|------------|----------|
| **HumanMessage** | User input | Developer | User's question/request |
| **AIMessage** | LLM response | Model Node | Text response + optional tool_calls |
| **ToolMessage** | Tool result | Tool Node | Tool execution result |
| **SystemMessage** | Instructions | create_agent | System prompt for LLM |

### State Update Mechanism

**AgentState Definition**:
```python
class AgentState(TypedDict):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    jump_to: NotRequired[JumpTo | None]
    structured_response: NotRequired[ResponseT]
```

**The `add_messages` Reducer**:

```python
def add_messages(existing: list[BaseMessage], new: list[BaseMessage]) -> list[BaseMessage]:
    """Merge new messages into existing list."""
    # Append new messages to existing
    return existing + new
```

**How State Updates Work**:

1. **Node returns partial state**:
   ```python
   return {"messages": [new_ai_message]}
   ```

2. **Pregel applies reducer**:
   ```python
   state["messages"] = add_messages(
       existing=state["messages"],
       new=[new_ai_message]
   )
   ```

3. **State accumulates messages**:
   ```python
   # Before: [HumanMessage]
   # After:  [HumanMessage, AIMessage]
   ```

### Message History Visualization

```mermaid
graph TD
    subgraph "Message History Growth"
        T0[Time 0:<br/>messages = empty]
        T1[Time 1:<br/>messages = HumanMessage]
        T2[Time 2:<br/>messages = HumanMessage, AIMessage]
        T3[Time 3:<br/>messages = ..., ToolMessage]
        T4[Time 4:<br/>messages = ..., AIMessage]
    end

    T0 -->|invoke called| T1
    T1 -->|Model Node| T2
    T2 -->|Tool Node| T3
    T3 -->|Model Node| T4

    style T0 fill:#DDA0DD
    style T1 fill:#87CEEB
    style T2 fill:#FFD700
    style T3 fill:#FFA500
    style T4 fill:#90EE90
```

---

## Design Patterns Used

### 1. State Machine Pattern

**Purpose**: Model agent execution as a graph with states and transitions.

**Implementation**:
- **States**: Nodes (model, tools)
- **Transitions**: Edges (START→model, model→tools, tools→model, model→END)
- **Conditions**: Routing functions (has tool_calls?)

**Diagram**:
```mermaid
stateDiagram-v2
    [*] --> model
    model --> tools: has tool_calls
    model --> [*]: no tool_calls
    tools --> model: always

    note right of model
        State Machine Pattern:
        - Nodes are states
        - Edges are transitions
        - Routing is conditional
    end note
```

**Benefits**:
- Clear execution flow
- Easy to visualize
- Supports loops and branching
- Enables checkpointing

### 2. Strategy Pattern

**Purpose**: LLM dynamically selects which tool to use.

**Implementation**:
- **Context**: Model Node
- **Strategy Interface**: BaseTool
- **Concrete Strategies**: get_weather, calculator, etc.
- **Strategy Selection**: LLM decides based on context

**Diagram**:
```mermaid
classDiagram
    class ModelNode {
        +execute(state)
    }

    class BaseTool {
        <<interface>>
        +name: str
        +description: str
        +invoke(args)
    }

    class GetWeatherTool {
        +invoke(city)
    }

    class CalculatorTool {
        +invoke(expression)
    }

    ModelNode --> BaseTool: uses
    BaseTool <|-- GetWeatherTool
    BaseTool <|-- CalculatorTool

    note for ModelNode "LLM selects strategy<br/>based on user input"
```

**Benefits**:
- Flexible tool selection
- Easy to add new tools
- LLM makes intelligent choices
- No hardcoded logic

### 3. Chain of Responsibility Pattern

**Purpose**: Middleware pipeline for request/response processing.

**Implementation**:
- **Handler**: Middleware interface
- **Chain**: List of middleware
- **Request**: ModelRequest
- **Response**: ModelResponse

**Diagram**:
```mermaid
graph LR
    Request[ModelRequest] --> M1[Middleware 1]
    M1 --> M2[Middleware 2]
    M2 --> M3[Middleware 3]
    M3 --> Model[LLM Call]
    Model --> M3R[Middleware 3]
    M3R --> M2R[Middleware 2]
    M2R --> M1R[Middleware 1]
    M1R --> Response[ModelResponse]

    style Request fill:#87CEEB
    style Response fill:#90EE90
    style Model fill:#FFD700
```

**Benefits**:
- Extensible processing pipeline
- Separation of concerns
- Easy to add logging, caching, etc.
- Supports pre/post processing

### 4. Observer Pattern

**Purpose**: Stream execution updates to observers.

**Implementation**:
- **Subject**: Pregel engine
- **Observers**: Stream consumers
- **Events**: Node execution, state updates
- **Notifications**: Yielded chunks

**Diagram**:
```mermaid
sequenceDiagram
    participant S as Subject (Pregel)
    participant O1 as Observer 1
    participant O2 as Observer 2

    S->>O1: notify(chunk 1)
    S->>O2: notify(chunk 1)
    S->>O1: notify(chunk 2)
    S->>O2: notify(chunk 2)
    S->>O1: notify(final state)
    S->>O2: notify(final state)

    Note over S,O2: Observer Pattern for streaming
```

**Benefits**:
- Real-time updates
- Multiple consumers
- Decoupled architecture
- Supports streaming UI

---

## Troubleshooting Guide

### Common Issues

#### Issue 1: Tool Not Called

**Symptoms**:
- LLM responds with text instead of calling tool
- Tool is available but not used

**Diagnosis Flowchart**:
```mermaid
graph TD
    Start[Tool not called] --> Q1{Tool properly<br/>decorated?}
    Q1 -->|No| Fix1[Add @tool decorator]
    Q1 -->|Yes| Q2{Tool description<br/>clear?}
    Q2 -->|No| Fix2[Improve description]
    Q2 -->|Yes| Q3{Tool passed to<br/>create_agent?}
    Q3 -->|No| Fix3[Add tool to tools list]
    Q3 -->|Yes| Q4{LLM supports<br/>tool calling?}
    Q4 -->|No| Fix4[Use compatible model]
    Q4 -->|Yes| Fix5[Check system prompt<br/>or LLM reasoning]

    style Fix1 fill:#90EE90
    style Fix2 fill:#90EE90
    style Fix3 fill:#90EE90
    style Fix4 fill:#90EE90
    style Fix5 fill:#FFD700
```

**Solutions**:
1. Ensure tool has `@tool` decorator
2. Write clear, descriptive tool docstrings
3. Verify tool is in `tools` list passed to `create_agent()`
4. Use a model that supports function calling (GPT-4, DeepSeek, etc.)
5. Adjust system prompt to encourage tool use

#### Issue 2: Infinite Loop

**Symptoms**:
- Agent keeps calling tools repeatedly
- Never reaches END state

**Diagnosis**:
```mermaid
sequenceDiagram
    participant A as Agent
    participant M as Model
    participant T as Tools

    A->>M: Call 1
    M-->>A: tool_calls
    A->>T: Execute
    T-->>A: result
    A->>M: Call 2
    M-->>A: tool_calls (again!)
    A->>T: Execute
    Note over A,T: Loop continues...

    rect rgb(255, 200, 200)
        Note over A,T: INFINITE LOOP DETECTED
    end rect
```

**Solutions**:
1. **Add max iterations**: Use `interrupt_after` parameter
   ```python
   agent = create_agent(model, tools, interrupt_after=["model"] * 10)
   ```

2. **Improve system prompt**: Tell LLM when to stop
   ```python
   system_prompt = "You are a helpful assistant. After getting tool results, provide a final answer."
   ```

3. **Check tool output**: Ensure tools return useful results
   ```python
   @tool
   def get_weather(city: str) -> str:
       # Bad: Returns empty string
       return ""

       # Good: Returns informative result
       return f"Weather in {city}: Sunny, 72°F"
   ```

#### Issue 3: Tool Execution Error

**Symptoms**:
- Tool raises exception
- Agent fails to handle error

**Error Handling Flow**:
```mermaid
graph TD
    Start[Tool Called] --> Try{Try Execute}
    Try -->|Success| Return[Return ToolMessage]
    Try -->|Exception| Catch[Catch Exception]
    Catch --> Log[Log Error]
    Log --> ErrorMsg[Create ToolMessage<br/>with error]
    ErrorMsg --> Return

    style Return fill:#90EE90
    style Catch fill:#FFA500
    style ErrorMsg fill:#FFD700
```

**Solutions**:
1. **Add error handling in tool**:
   ```python
   @tool
   def get_weather(city: str) -> str:
       try:
           # API call
           return fetch_weather(city)
       except Exception as e:
           return f"Error fetching weather: {str(e)}"
   ```

2. **Use middleware for error handling**:
   ```python
   def error_handling_middleware(request, next):
       try:
           return next(request)
       except Exception as e:
           return ModelResponse(result=[AIMessage(content=f"Error: {e}")])
   ```

### Debug Sequence Diagram

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant A as Agent
    participant M as Model Node
    participant T as Tool Node

    Dev->>A: invoke(input, debug=True)
    Note over A: Enable debug logging
    A->>M: Execute model_node
    Note over M: Log: Calling LLM with messages
    M->>M: Log: Tool definitions bound
    M-->>A: Log: AIMessage received
    A->>A: Log: Routing decision
    A->>T: Execute tool_node
    Note over T: Log: Executing get_weather
    T-->>A: Log: ToolMessage created
    A->>M: Execute model_node
    M-->>A: Log: Final AIMessage
    A-->>Dev: Return state with logs

    Note over Dev,T: Debug mode provides detailed logs
```

**Enable Debug Mode**:
```python
agent = create_agent(model, tools, system_prompt, debug=True)
result = agent.invoke({"messages": [...]})
```

---

## Appendix

### Glossary

| Term | Definition | Icon |
|------|------------|------|
| **Agent** | Autonomous system that uses tools to accomplish tasks | 🤖 |
| **LLM** | Large Language Model (e.g., GPT-4, DeepSeek) | 🧠 |
| **Tool** | Function that agent can call (e.g., get_weather) | 🔧 |
| **State** | Current conversation history and metadata | 💾 |
| **Node** | Execution unit in state graph (model, tools) | 🔵 |
| **Edge** | Transition between nodes | ➡️ |
| **Routing** | Decision logic for which node to execute next | 🔀 |
| **Message** | Unit of communication (Human, AI, Tool, System) | 💬 |
| **StateGraph** | State machine definition | 🔄 |
| **Pregel** | Execution engine for state graphs | ⚙️ |
| **Middleware** | Request/response processing pipeline | 🔗 |
| **Checkpointing** | Saving state for persistence/resume | 💾 |

### Reference Architecture

**Complete System Diagram**:
```mermaid
graph TB
    subgraph "Developer Interface"
        Dev[👤 Developer]
    end

    subgraph "LangChain Agent System"
        Factory[create_agent]
        Agent[CompiledStateGraph]

        subgraph "Execution Engine (Pregel)"
            Executor[Pregel Executor]
            State[Agent State]
        end

        subgraph "Nodes"
            ModelNode[Model Node]
            ToolNode[Tool Node]
        end

        subgraph "Middleware"
            MW1[Middleware 1]
            MW2[Middleware 2]
        end
    end

    subgraph "External Systems"
        LLM[🧠 LLM API]
        Tools[🔧 External Tools]
    end

    Dev -->|create_agent| Factory
    Factory -->|returns| Agent
    Dev -->|invoke| Agent
    Agent --> Executor
    Executor --> State
    Executor --> ModelNode
    Executor --> ToolNode
    ModelNode --> MW1
    MW1 --> MW2
    MW2 --> LLM
    ToolNode --> Tools

    style Agent fill:#90EE90
    style ModelNode fill:#FFD700
    style ToolNode fill:#FFA500
    style Dev fill:#87CEEB
```

### Comparison with Alternatives

| Feature | LangChain Agent | LangGraph (Manual) | Custom Implementation |
|---------|----------------|-------------------|----------------------|
| **Ease of Use** | ⭐⭐⭐⭐⭐ High | ⭐⭐⭐ Medium | ⭐ Low |
| **Flexibility** | ⭐⭐⭐ Medium | ⭐⭐⭐⭐⭐ High | ⭐⭐⭐⭐⭐ High |
| **Tool Support** | ⭐⭐⭐⭐⭐ Excellent | ⭐⭐⭐⭐ Good | ⭐⭐ Manual |
| **Streaming** | ⭐⭐⭐⭐⭐ Built-in | ⭐⭐⭐⭐⭐ Built-in | ⭐⭐ Manual |
| **Checkpointing** | ⭐⭐⭐⭐⭐ Built-in | ⭐⭐⭐⭐⭐ Built-in | ⭐ Manual |
| **Learning Curve** | ⭐⭐⭐⭐ Easy | ⭐⭐⭐ Medium | ⭐ Hard |
| **Best For** | Quick prototypes | Complex workflows | Full control |

**Decision Tree**:
```mermaid
graph TD
    Start[Need an agent?] --> Q1{Simple tool use?}
    Q1 -->|Yes| UseAgent[✅ Use create_agent]
    Q1 -->|No| Q2{Complex workflow?}
    Q2 -->|Yes| UseLangGraph[✅ Use LangGraph manually]
    Q2 -->|No| Q3{Need full control?}
    Q3 -->|Yes| Custom[✅ Custom implementation]
    Q3 -->|No| UseAgent

    style UseAgent fill:#90EE90
    style UseLangGraph fill:#FFD700
    style Custom fill:#FFA500
```

### Further Reading

**Official Documentation**:
- [LangChain Agents](https://python.langchain.com/docs/modules/agents/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Tool Calling Guide](https://python.langchain.com/docs/modules/model_io/chat/function_calling/)

**Related Concepts**:
- ReAct Pattern (Reasoning + Acting)
- Function Calling in LLMs
- State Machines and Graph Theory
- Streaming Architectures

**Example Code**:
- `weather_agent02.py` - Simple weather agent
- LangChain Examples Repository
- LangGraph Tutorials

---

## Quick Reference Cards

### Card 1: Creating an Agent

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# 1. Define tools
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"Sunny in {city}"

# 2. Initialize model
model = ChatOpenAI(model="gpt-4")

# 3. Create agent
agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant"
)

# 4. Invoke agent
result = agent.invoke({
    "messages": [{"role": "user", "content": "What's the weather in SF?"}]
})

# 5. Get final response
final_message = result["messages"][-1]
print(final_message.content)
```

### Card 2: Agent Execution Flow

```
User Input
    ↓
[START]
    ↓
Model Node (LLM + Tools)
    ↓
Has tool_calls?
    ├─ YES → Tool Node → (loop back to Model Node)
    └─ NO  → [END]
    ↓
Return Final State
```

### Card 3: Message Types

```python
# User input
HumanMessage(content="What's the weather?")

# LLM response with tool call
AIMessage(
    content="I'll check...",
    tool_calls=[{"name": "get_weather", "args": {"city": "SF"}}]
)

# Tool result
ToolMessage(
    content="Sunny, 72°F",
    name="get_weather",
    tool_call_id="call_123"
)

# Final LLM response
AIMessage(content="The weather in SF is sunny, 72°F!")
```

### Card 4: Debugging Tips

```python
# Enable debug mode
agent = create_agent(model, tools, debug=True)

# Stream execution
for chunk in agent.stream({"messages": [...]}):
    print(chunk)

# Inspect graph structure
print(agent.get_graph().draw_ascii())

# Add max iterations
agent = create_agent(
    model, tools,
    interrupt_after=["model"] * 10  # Max 10 iterations
)
```

---

## Conclusion

This guide has covered the LangChain Agent architecture from multiple perspectives:

1. **Conceptual**: What agents are and why they're useful
2. **Architectural**: C4 diagrams showing system structure
3. **Implementation**: Detailed code-level explanation
4. **Runtime**: How agents execute and handle state
5. **Practical**: Troubleshooting and debugging tips

**Key Takeaways**:
- Agents are state machines that autonomously use tools
- `create_agent()` builds a StateGraph with model and tool nodes
- `agent.invoke()` executes the graph until completion
- Messages accumulate in state, forming conversation history
- Routing logic determines when to call tools vs. return final answer

**Next Steps**:
1. Try the example code in `weather_agent02.py`
2. Experiment with different tools and system prompts
3. Explore streaming and checkpointing features
4. Build your own custom agents

---

**Document Version**: 1.0
**Last Updated**: 2026-02-05
**Total Diagrams**: 25+ Mermaid diagrams
**Total Lines**: ~1,100 lines
**Target Audience**: Beginners to Advanced Developers
