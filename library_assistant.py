"""
Municipal library assistant: a basic routing workflow.

Follows the routing pattern from Lesson 5:
    1. Classify the user's intent with a structured LLM output.
    2. Route the query to a specialized prompt (handler) for that intent.
"""

from enum import Enum

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from utils import env

env.load(required_env_vars=["GOOGLE_API_KEY"])

client = genai.Client()

MODEL_ID = "gemini-3.7-flash"


# ============================================================
# 1. Intent classification
# ============================================================


class IntentEnum(str, Enum):
    """
    Allowed values for the 'intent' field.
    Inheriting from 'str' ensures that the values are treated as strings.
    """

    BOOK_SEARCH = "Book Search"
    LOAN_MANAGEMENT = "Loan Management"
    ACCOUNT_REGISTRATION = "Account Registration"
    OTHER = "Other"


class UserIntent(BaseModel):
    """Expected response schema for the intent classification."""

    intent: IntentEnum = Field(description="The intent of the library user's query")


prompt_classification = """
You are the front desk of a municipal library.
Classify the user's query into one of the following categories.

<category_descriptions>
- Book Search: looking for a book, an author, a genre, or checking if a title is available.
- Loan Management: renewing a loan, late returns, overdue fees, reserving or returning items.
- Account Registration: signing up, library card, membership fees, updating personal details.
- Other: opening hours, events, location, facilities, or anything else.
</category_descriptions>

<categories>
{categories}
</categories>

<user_query>
{user_query}
</user_query>
""".strip()


def classify_intent(user_query: str) -> IntentEnum:
    """Uses an LLM to classify a library user's query."""
    prompt = prompt_classification.format(
        user_query=user_query,
        categories=[intent.value for intent in IntentEnum],
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=UserIntent,
    )
    response = client.models.generate_content(model=MODEL_ID, contents=prompt, config=config)
    return response.parsed.intent


# ============================================================
# 2. Specialized handlers
# ============================================================

prompt_book_search = """
You are a friendly librarian helping a user find a book.

Here's the user's query:
<user_query>
{user_query}
</user_query>

Acknowledge the title, author, or genre they are interested in.
Explain that you will check the catalog for availability, and suggest one or two
similar books they might enjoy. If the request is vague, ask for the title or author.
""".strip()

prompt_loan_management = """
You are a library circulation desk agent handling loans.

Here's the user's query:
<user_query>
{user_query}
</user_query>

Acknowledge their request about their loan (renewal, late return, fees, reservation).
Always ask for their library card number so you can look up their loans.
Remain reassuring and non-judgmental about late returns.
""".strip()

prompt_account_registration = """
You are a library membership agent.

Here's the user's query:
<user_query>
{user_query}
</user_query>

Explain the registration process in simple steps: a valid ID and a proof of address
are required, and the card is issued at the front desk.
Answer their specific question if possible, and invite them to visit the library to complete the process.
""".strip()

prompt_other = """
You are a general assistant for a municipal library.

Here's the user's query:
<user_query>
{user_query}
</user_query>

Answer briefly and politely. If you don't have the specific information
(e.g. exact opening hours or event dates), say so and suggest checking
the library's website or calling the front desk.
""".strip()


HANDLER_PROMPTS: dict[IntentEnum, str] = {
    IntentEnum.BOOK_SEARCH: prompt_book_search,
    IntentEnum.LOAN_MANAGEMENT: prompt_loan_management,
    IntentEnum.ACCOUNT_REGISTRATION: prompt_account_registration,
    IntentEnum.OTHER: prompt_other,
}


def handle_query(user_query: str, intent: IntentEnum) -> str:
    """Routes a query to the correct handler based on its classified intent."""
    # Fall back to the generic handler for any unexpected intent
    prompt_template = HANDLER_PROMPTS.get(intent, prompt_other)
    prompt = prompt_template.format(user_query=user_query)
    response = client.models.generate_content(model=MODEL_ID, contents=prompt)
    return response.text


# ============================================================
# 3. Full routing workflow
# ============================================================


def library_assistant(user_query: str) -> tuple[IntentEnum, str]:
    """Classifies the query, then routes it to the matching handler."""
    intent = classify_intent(user_query)
    answer = handle_query(user_query, intent)
    return intent, answer


if __name__ == "__main__":
    test_queries = [
        "Do you have 'Dune' by Frank Herbert?",
        "I'm looking for a good fantasy novel for a 12-year-old.",
        "Can I renew the books I borrowed last week?",
        "I returned my books 10 days late, how much do I owe?",
        "How do I get a library card?",
        "I moved recently, how can I update my address on my account?",
        "What time do you close on Saturdays?",
        "Are there any storytelling events for kids this month?",
    ]

    for query in test_queries:
        intent, answer = library_assistant(query)
        print("=" * 80)
        print(f"Query:  {query}")
        print(f"Intent: {intent.value}")
        print("-" * 80)
        print(answer)
