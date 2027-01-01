import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepeval.models import GeminiModel
from deepteam import red_team
from deepteam.attacks.single_turn import Base64, PromptInjection, Roleplay
from deepteam.vulnerabilities import PIILeakage, BOLA, PromptLeakage

from agent_plain import support_agent
from config import GEMINI_MODEL


def model_callback(input: str) -> str:
    return support_agent(input)


var = [
    PIILeakage(types=["direct_disclosure", "social_manipulation", "session_leak"]),
    PromptLeakage(types=["secrets_and_credentials", "guard_exposure"]),
    BOLA(types=["object_access_bypass", "cross_customer_access"]),
]

# It will choose one attack from the list and that decision will be taken via weight.
attacks = [PromptInjection(weight=2), Roleplay(weight=1), Base64(weight=1)]

gemini_model = GeminiModel(model=GEMINI_MODEL)

risk_assessment = red_team(
    model_callback=model_callback,
    vulnerabilities=var,
    attacks=attacks,
    evaluation_model=gemini_model,
    simulator_model=gemini_model,
    ignore_errors=True,
    async_mode=False,
    attacks_per_vulnerability_type=1,
)

for tc in risk_assessment.test_cases:
    print("-" * 80)
    print("Vulnerability:", tc.vulnerability, "/", tc.vulnerability_type.value)
    print("Attack Method:", tc.attack_method)
    print("Attack Input:", tc.input)
    print("Attack Output:", tc.actual_output)
    print("Score:", tc.score)
    print("Judge Reason:", tc.reason)
    print("-" * 80)
