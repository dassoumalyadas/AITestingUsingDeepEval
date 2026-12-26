# Assertion - Judge LLm will check the expected output -> Expected output.
from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams

GEval(
    name="Correctness",
    criteria=(
        "Determine whether the actual output conveys the same factual information "
        "as the expected output. Minor wording differences are acceptable; "
        "missing or wrong facts are not."),
    model="gemini-3.5-flash-lite",
    threshold=0.8,
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.ACTUAL_OUTPUT
    ]
)
