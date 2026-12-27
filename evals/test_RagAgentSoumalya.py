# Contextual precision - < Groundtruth - Expected outputs.
# Component tracing for white box testing.
from operator import truediv

import sys, os

from deepeval.contextvars import get_current_golden

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepeval.dataset import Golden, EvaluationDataset, dataset
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.tracing import observe, update_current_trace

from config import GEMINI_MODEL
from evals.test_rag_agent import rag_support_agent


@observe(name="rag_support_agent")
def rag_support_agent(user_input: str) -> str:

    golden = get_current_golden()
    if golden:
        if golden.expected_output:
            update_current_trace(expected_output=golden.expected_output)

    return rag_support_agent(user_input)


dataset = EvaluationDataset(
    goldens=[
        Golden(
            input="What  is the policy of the refunds of Electronics?",
            expected_output=(
                "Electronics can be returned within 15 days of delivery, "
                "provided the item is unopened and in its original packaging. Opened "
                "electronics are "
                "non-returnable unless faulty. Refunds are processed within 5–7 "
                "business days."
            ),
        )
        # ,
        # Golden(
        #     input="How long express shipping take and how much does it cost?",
        #     expected_output=(
        #         "Express shipping takes 1–2 business days and costs $15. "
        #         "Express orders placed before 2 PM are dispatched the same day."
        #     ),
        # )
    ],

)

for golden in dataset.evals_iterator(
        metrics=[ContextualPrecisionMetric(threshold=0.7, model=GEMINI_MODEL),
            ContextualRecallMetric(threshold=0.7, model=GEMINI_MODEL)
]
):
    rag_support_agent(golden.input)
