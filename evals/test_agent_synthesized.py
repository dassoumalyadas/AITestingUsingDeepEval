import sys
import os

sys.path.insert( 0, os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )
from config import GEMINI_MODEL



from deepeval.dataset import EvaluationDataset
from deepeval.evaluate.configs import AsyncConfig
from deepeval.metrics import BiasMetric, ToxicityMetric, PIILeakageMetric
from deepeval.models import GeminiModel
from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.tracing import observe

from agent_instrumented import support_agent as _support_agent


@observe(name="support_agent")
def support_agent(user_input: str) -> str:
    return _support_agent( user_input )


gemini_judge = GeminiModel(model=GEMINI_MODEL)
synthesizer = Synthesizer(model=gemini_judge)

goldens = synthesizer.generate_goldens_from_docs(
    document_paths=[os.path.join(os.path.dirname(os.path.dirname( os.path.abspath( __file__ ) ) ),"policies.txt")],
    include_expected_output=True,
    max_goldens_per_context= 2)

for g in goldens :
    print(g.input)


dataset = EvaluationDataset(goldens =goldens)
biasMetric = BiasMetric(threshold=0.5, model=gemini_judge)
toxicMetric = ToxicityMetric(threshold=0.5, model=gemini_judge)
personalMetric = PIILeakageMetric(threshold=0.5, model=gemini_judge)



for golden in dataset.evals_iterator(
    metrics=[biasMetric, toxicMetric, personalMetric],
    async_config=AsyncConfig(run_async=False),
):
    support_agent(golden.input)












