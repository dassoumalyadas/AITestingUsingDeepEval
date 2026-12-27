from unicodedata import name

from deepeval.contextvars import get_current_golden
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate.configs import AsyncConfig
from deepeval.metrics import TaskCompletionMetric, ToolCorrectnessMetric
from deepeval.models import GeminiModel
from deepeval.test_case import ToolCall
from deepeval.tracing import observe, update_current_trace

from agent_instrumented import support_agent as _support_agent
from config import GEMINI_MODEL

# We need to create instance of Evals iterator class and pass the test cases/Goldens
dataset = EvaluationDataset(
    goldens=[
        Golden(
            input="Where is my order ORD-1042?",
            expected_tools=[ToolCall(name="get_order_status")],
        ),
    Golden(
        input="What is the refund policy for Electronics?",
        expected_tools=[ToolCall(name="get_refund_policy")],
    ),
    ], )


# Using the @observe tracing we are enabling the tracing context with the agent.Spy
# with our test.
@observe(name="support_agent")
def support_agent(user_input: str) -> str:

    golden = get_current_golden()
    if golden:
        if golden.expected_tools:
            update_current_trace(expected_tools=golden.expected_tools)
        if golden.expected_output:
            update_current_trace(expected_output=golden.expected_output)

    return _support_agent(user_input)


gemini_judge = GeminiModel(model=GEMINI_MODEL)

# This is the Task completion metric.
task_completion = TaskCompletionMetric(
    threshold=0.5,
    model=gemini_judge,
)

# This is the Tool correctness metric.
metric_toolCorrectNess = ToolCorrectnessMetric(model=gemini_judge)

# Looping through the test cases in the data set Eval iterator. Metrics will read the
# response of the LLMs bases on the testcases/Goldens then will evaluate the outputs.
for golden in dataset.evals_iterator(
    metrics=[task_completion, metric_toolCorrectNess],
    async_config=AsyncConfig(run_async=False),
):
    support_agent(golden.input)
