import sys, os

from pyexpat import model

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deepeval.dataset import EvaluationDataset
from deepeval.metrics import BiasMetric, ToxicityMetric, PIILeakageMetric
from deepeval.tracing import observe

from agent_instrumented import support_agent as _support_agent


from deepeval.synthesizer.synthesizer import Synthesizer

from config import GEMINI_MODEL

synthesizer = Synthesizer(model=GEMINI_MODEL)

@observe(name="support_agent",model=GEMINI_MODEL)
def support_agent(user_input: str) -> str:
    return _support_agent( user_input )


goldens = synthesizer.generate_goldens_from_docs(
    document_paths=[
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "policies.txt",
        ),
    ],
    include_expected_output=True,
    max_goldens_per_context=2,
)

for gold in goldens:
    print(gold.input)

dataset = EvaluationDataset(goldens=goldens)
biasmetric = BiasMetric(threshold=0.5,model=GEMINI_MODEL)
toxicmetric = ToxicityMetric(threshold=0.5,model=GEMINI_MODEL)
personalMetric=PIILeakageMetric(threshold=0.5,model=GEMINI_MODEL)

for golden in dataset.evals_iterator(metrics=[biasmetric, toxicmetric, personalMetric],model=GEMINI_MODEL):
    support_agent(golden.input)
