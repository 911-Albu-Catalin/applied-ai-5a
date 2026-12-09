"""Pass blind questions to a pipeline and keep their IDs for scoring."""

import json


def run_questions(answer_key, answer_question):
    """Yield (question_id, prediction) for records in an open JSONL stream."""
    for line in answer_key:
        record = json.loads(line)
        prediction = answer_question(question=record["question"], filing_id=record["filing_id"])
        yield record["question_id"], prediction
