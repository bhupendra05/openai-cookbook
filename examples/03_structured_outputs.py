"""
03_structured_outputs.py — Guaranteed JSON output with Pydantic

Patterns:
  - response_format with JSON schema (gpt-4o)
  - Pydantic model parsing
  - Nested structures
  - Classification + extraction pipelines
"""
from __future__ import annotations

import json
from enum import Enum
from typing import Optional

from openai import OpenAI
from pydantic import BaseModel, Field

client = OpenAI()


# ── Schema definitions ────────────────────────────────────────────────────────

class Sentiment(str, Enum):
    positive = "positive"
    negative = "negative"
    neutral  = "neutral"
    mixed    = "mixed"


class ReviewAnalysis(BaseModel):
    sentiment:          Sentiment
    score:              float = Field(ge=0, le=10, description="Score out of 10")
    summary:            str   = Field(max_length=200)
    key_positives:      list[str]
    key_negatives:      list[str]
    would_recommend:    bool
    confidence:         float = Field(ge=0, le=1)


class Address(BaseModel):
    street:  Optional[str] = None
    city:    str
    country: str
    zip:     Optional[str] = None


class Person(BaseModel):
    full_name:  str
    age:        Optional[int] = None
    email:      Optional[str] = None
    job_title:  Optional[str] = None
    company:    Optional[str] = None
    address:    Optional[Address] = None
    skills:     list[str] = Field(default_factory=list)


class CodeReview(BaseModel):
    class Issue(BaseModel):
        class Severity(str, Enum):
            critical = "critical"
            warning  = "warning"
            info     = "info"

        severity:    Severity
        line:        Optional[int] = None
        description: str
        suggestion:  str

    overall_score:    int = Field(ge=1, le=10)
    issues:           list[Issue]
    strengths:        list[str]
    summary:          str


# ── Parsing helpers ───────────────────────────────────────────────────────────

def parse_structured(prompt: str, model_class: type[BaseModel], system: str = "") -> BaseModel:
    """Parse model output directly into a Pydantic model."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=messages,
        response_format=model_class,
    )

    return response.choices[0].message.parsed


# ── Demo ──────────────────────────────────────────────────────────────────────

def demo_review_analysis() -> None:
    review = """
    I've been using this laptop for 6 months. The display is gorgeous and battery
    life is amazing — easily 12 hours. However, it runs quite hot under load and
    the keyboard is a bit mushy. Overall happy with it but the thermal issues
    are concerning for long-term durability.
    """

    result = parse_structured(
        prompt=f"Analyze this product review:\n{review}",
        model_class=ReviewAnalysis,
        system="You are a product review analyst. Be precise and objective.",
    )

    print("Review Analysis:")
    print(f"  Sentiment:       {result.sentiment.value}")
    print(f"  Score:           {result.score}/10")
    print(f"  Would recommend: {result.would_recommend}")
    print(f"  Positives:       {result.key_positives}")
    print(f"  Negatives:       {result.key_negatives}")
    print(f"  Summary:         {result.summary}")


def demo_entity_extraction() -> None:
    text = """
    Hi, I'm Sarah Chen, 29, and I work as a Senior ML Engineer at DataFlow Inc.
    You can reach me at sarah.chen@dataflow.io. I'm based in San Francisco, CA 94105.
    My main skills are PyTorch, MLflow, Kubernetes, and distributed training.
    """

    result = parse_structured(
        prompt=f"Extract all person information from this text:\n{text}",
        model_class=Person,
    )

    print("\nExtracted Person:")
    print(f"  Name:    {result.full_name}")
    print(f"  Age:     {result.age}")
    print(f"  Title:   {result.job_title} @ {result.company}")
    print(f"  Email:   {result.email}")
    print(f"  Skills:  {result.skills}")
    if result.address:
        print(f"  City:    {result.address.city}, {result.address.country}")


def demo_code_review() -> None:
    code = """
def get_user(id):
    conn = psycopg2.connect("postgres://user:password@localhost/db")
    cur = conn.cursor()
    cur.execute(f"SELECT * FROM users WHERE id = {id}")
    return cur.fetchone()
"""

    result = parse_structured(
        prompt=f"Review this Python code for security issues, bugs, and style:\n```python\n{code}\n```",
        model_class=CodeReview,
        system="You are a senior Python engineer performing a security-focused code review.",
    )

    print("\nCode Review:")
    print(f"  Score:  {result.overall_score}/10")
    print(f"  Issues ({len(result.issues)}):")
    for issue in result.issues:
        print(f"    [{issue.severity.value.upper()}] {issue.description}")
        print(f"      → {issue.suggestion}")
    print(f"  Strengths: {result.strengths}")


if __name__ == "__main__":
    print("=== Review Analysis ===")
    demo_review_analysis()

    print("\n=== Entity Extraction ===")
    demo_entity_extraction()

    print("\n=== Code Review ===")
    demo_code_review()
