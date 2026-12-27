# Assertion - Judge LLm will check the expected output -> Expected output.
import sys, os

sys.path.insert( 0, os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )
from config import GEMINI_MODEL

from deepeval import dataset, metrics
from deepeval.contextvars import get_current_golden
from deepeval.dataset import Golden
from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams
from deepeval.tracing import observe, update_current_trace
from google.genai.types import EvaluationDataset

from evals.test_customMetricEvals import correctness
from agent_instrumented import support_agent as _support_agent
#Trace have expected values and actual values
@observe(name="support_agent")
def support_agent(user_input: str) -> str:
    golden = get_current_golden()
    if golden:
        if golden.expected_tools:
            update_current_trace( expected_tools=golden.expected_tools )
        if golden.expected_output:
            update_current_trace( expected_output=golden.expected_output )

    return _support_agent( user_input )

GEval(
    name="Correctness",
    criteria=(
        "Determine whether the actual output conveys the same factual information "
        "as the expected output. Minor wording differences are acceptable; "
        "missing or wrong facts are not."),
    model=GEMINI_MODEL,
    threshold=0.8,
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ],
)
EvaluationDataset(
    goldens=[
        Golden(input="Wherer is my order ORD-1042",
        expected_output="order ORD-1042 is shipped will arrive in may 13th"),
    ],
)

for golden in dataset.evalsIterator(metrics=[correctness]):
  support_agent(golden.input)