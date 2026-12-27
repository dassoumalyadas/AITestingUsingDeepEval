from deepeval.evaluate import evaluate
from deepeval.metrics import TaskCompletionMetric
from deepeval.test_case import LLMTestCase

from agent_plain import support_agent
from config import GEMINI_MODEL

actual_output= support_agent("Where is my order ORD-1042?")

test_case=LLMTestCase(

    input="Where is my order ORD-1042",
    actual_output=actual_output
)
evaluate(test_cases=[test_case],
        metrics=[TaskCompletionMetric(threshold=0.5,model=GEMINI_MODEL)])