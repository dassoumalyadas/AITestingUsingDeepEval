import sys, os
sys.path.insert( 0, os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )

from evals.test_chatBotCustomMetricsSoumalya import  Correctness

from config import GEMINI_MODEL

from deepeval.evaluate import evaluate
from deepeval.metrics import (
    TurnRelevancyMetric,
    KnowledgeRetentionMetric,
    ConversationCompletenessMetric,
)
from deepeval.test_case import ConversationalTestCase, Turn

from chatbot import chat
turns=[]
history = []
for user_msg in [
    "Hi! I placed an order last week, the order ID is ORD-1042.",
    "Is it going to arrive on time?",
    "What was the ETA you just mentioned?",  # tests memory retention
    "Can I upgrade to express shipping?",
]:
    reply, history, _ = chat(user_msg, history)
    turns.append(Turn(role="user", content=user_msg))
    turns.append(Turn(role="assistant", content=reply))

test_case = ConversationalTestCase(
    turns=turns,
)

evaluate(test_cases=[test_case], metrics=[TurnRelevancyMetric(threshold=0.5,model=GEMINI_MODEL)
                                        # ,KnowledgeRetentionMetric(threshold=0.5,model=GEMINI_MODEL),
                                        ,Correctness(threshold=0.5)])
