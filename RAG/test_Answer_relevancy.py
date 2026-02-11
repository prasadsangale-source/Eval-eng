from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import GeminiModel
from dotenv import load_dotenv

load_dotenv()

metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=GeminiModel('gemini-2.5-flash-lite'),
    include_reason=True
)

test_case = LLMTestCase(
    input="What if these shoes don't fit?",
    actual_output="I was feeling hungry yesterday"
)

evaluate(test_cases=[test_case], metrics=[metric])