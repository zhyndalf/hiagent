from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.tools import tool
import os
import asyncio
import time

# Step 1: Initialize the chat model
model = init_chat_model(
    model="deepseek-chat",
    model_provider="deepseek",
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    timeout=20,
    max_retries=0,
)

# Step 2: Define your tools
@tool
def calculator(expression: str) -> str:
    """Useful for math calculations. Input should be a valid Python expression like '25 * 47'."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {str(e)}"

tools = [calculator]

# Step 3: Create agent using the model
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="You are a helpful assistant.",
    debug=True
)


# ============================================================================
# DEMONSTRATION: Why Async? What are the benefits?
# ============================================================================

async def simulate_io_operation(name: str, duration: float) -> str:
    """
    Simulates an I/O-bound operation (like API calls, database queries, file I/O).
    This is where async shines - while waiting, other tasks can run!
    """
    print(f"  [{name}] Starting operation (will take {duration}s)...")
    await asyncio.sleep(duration)  # Simulates waiting for I/O (network, disk, etc.)
    print(f"  [{name}] Completed!")
    return f"{name} result"


def simulate_io_operation_sync(name: str, duration: float) -> str:
    """
    Synchronous version - blocks the entire program while waiting.
    Nothing else can run during this time!
    """
    print(f"  [{name}] Starting operation (will take {duration}s)...")
    time.sleep(duration)  # Blocks the entire thread
    print(f"  [{name}] Completed!")
    return f"{name} result"


async def demo_async_concurrent():
    """
    BENEFIT #1: CONCURRENCY
    Run multiple I/O operations at the same time without threads!
    """
    print("\n" + "="*70)
    print("ASYNC DEMO: Running 3 operations CONCURRENTLY")
    print("="*70)

    start = time.time()

    # asyncio.gather runs all tasks concurrently
    # While one task waits, others can progress!
    results = await asyncio.gather(
        simulate_io_operation("Task 1", 2.0),
        simulate_io_operation("Task 2", 1.5),
        simulate_io_operation("Task 3", 1.0),
    )

    elapsed = time.time() - start
    print(f"\n✓ All 3 tasks completed in {elapsed:.2f}s (concurrent execution)")
    print(f"  Expected: ~2.0s (longest task), Got: {elapsed:.2f}s")
    return results


def demo_sync_sequential():
    """
    COMPARISON: Synchronous version runs one at a time.
    """
    print("\n" + "="*70)
    print("SYNC DEMO: Running 3 operations SEQUENTIALLY")
    print("="*70)

    start = time.time()

    # Each operation blocks until complete
    results = [
        simulate_io_operation_sync("Task 1", 2.0),
        simulate_io_operation_sync("Task 2", 1.5),
        simulate_io_operation_sync("Task 3", 1.0),
    ]

    elapsed = time.time() - start
    print(f"\n✓ All 3 tasks completed in {elapsed:.2f}s (sequential execution)")
    print(f"  Expected: ~4.5s (sum of all), Got: {elapsed:.2f}s")
    return results


async def demo_agent_with_multiple_queries():
    """
    BENEFIT #2: REAL-WORLD USE CASE
    When using agents, you often need to make multiple API calls.
    Async allows the agent to handle multiple requests efficiently!
    """
    print("\n" + "="*70)
    print("AGENT DEMO: Multiple queries with async agent")
    print("="*70)

    queries = [
        "What is 25 * 47?",
        "What is 100 + 200?",
        "What is 50 / 5?",
    ]

    start = time.time()

    # Run multiple agent queries concurrently
    # Each query involves network I/O to the LLM API
    tasks = []
    for i, query in enumerate(queries, 1):
        print(f"\n[Query {i}] Starting: {query}")
        inputs = {"messages": [{"role": "user", "content": query}]}
        tasks.append(agent.ainvoke(inputs))

    # Wait for all queries to complete
    results = await asyncio.gather(*tasks)

    elapsed = time.time() - start
    print(f"\n✓ All {len(queries)} agent queries completed in {elapsed:.2f}s")
    print(f"  (If run sequentially, would take much longer!)")

    return results


async def demo_async_benefits():
    """
    Main demonstration showing why async is beneficial.
    """
    print("\n" + "="*70)
    print("WHY ASYNC? DEMONSTRATION")
    print("="*70)
    print("\nAsync programming is beneficial for I/O-bound operations because:")
    print("1. CONCURRENCY: Run multiple operations at once without threads")
    print("2. EFFICIENCY: Don't waste time waiting - do other work instead")
    print("3. SCALABILITY: Handle thousands of concurrent operations")
    print("4. RESPONSIVENESS: Keep your app responsive while waiting for I/O")
    print("\nLet's see the difference...\n")

    # Demo 1: Show sync vs async timing difference
    demo_sync_sequential()
    await demo_async_concurrent()

    print("\n" + "="*70)
    print("KEY INSIGHT:")
    print("="*70)
    print("Async took ~2s (concurrent), Sync took ~4.5s (sequential)")
    print("That's a 2.25x speedup! And it scales with more operations.")
    print("\nThis is why agent.ainvoke() is async - it waits for API responses!")
    print("While waiting for one API call, it can handle other requests.")


async def main():
    """
    Main entry point - demonstrates async concepts and runs the agent.
    """
    # First, demonstrate async benefits
    await demo_async_benefits()

    # Then, show real agent usage with multiple queries
    await demo_agent_with_multiple_queries()

    # Finally, run a single agent query
    print("\n" + "="*70)
    print("SINGLE AGENT QUERY EXAMPLE")
    print("="*70)
    inputs = {"messages": [{"role": "user", "content": "What is 25 * 47?"}]}
    result = await agent.ainvoke(inputs)
    print("\n=== FINAL RESULT ===")
    print(result)


if __name__ == "__main__":
    # asyncio.run() is the entry point for async programs
    # It creates an event loop, runs the async function, and cleans up
    asyncio.run(main())
