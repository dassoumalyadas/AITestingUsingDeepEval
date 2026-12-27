from deepeval.metrics import GEval, ConversationalGEval
from deepeval.test_case import SingleTurnParams

from config import GEMINI_MODEL
from evals.test_customMetricEvals import correctness

Correctness=ConversationalGEval(
    name="Correctness",
    criteria=(
        "Did the chatbot fully resolve the customer issue?",
        "It should use tools when needed to get the job done asked by customer"
    ),
    model=GEMINI_MODEL,
    threshold=0.9,
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ]
)