
"""Pydantic schemas for AI QA evaluation results."""

from pydantic import BaseModel, Field, StrictBool, StrictInt


class AIEvaluation(BaseModel):
    """Validate one AI response evaluation."""

    accuracy_score: StrictInt = Field(
        ...,
        ge=1,
        le=10,
        description="Accuracy score between 1 and 10",
    )

    hallucination: StrictBool = Field(
        ...,
        description="Whether the response contains hallucinations",
    )

    justification: str = Field(
        ...,
        min_length=1,
        description="Explanation of the evaluation",
    )
