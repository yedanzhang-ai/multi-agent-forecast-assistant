"""Utility functions for query rewriting and response extraction."""

from langchain_core.messages import BaseMessage
from config import llm_rag, logger, INPUT_GUARDRAILS
from prompts import QUERY_REWRITE_PROMPT


def extract_agent_response(messages: list[BaseMessage]) -> str:
    """Extract the last agent response, bypassing the supervisor's summary.

    Walks messages in reverse to find the most recent rag_agent or sql_agent
    response that is not a transfer message and has meaningful content.

    Args:
        messages: List of LangChain message objects from the supervisor graph.

    Returns:
        The agent's response text, or the last message content as fallback.
    """
    for msg in reversed(messages):
        name = getattr(msg, "name", None)
        if name in ("rag_agent", "sql_agent"):
            raw = msg.content
            content = " ".join(part if isinstance(part, str) else part.get("text", "") for part in raw) if isinstance(raw, list) else raw
            content = content.strip()
            if content.lower().startswith("transferring"):
                continue
            if len(content) > 30:
                return content
    # Fallback to last message if no agent message found
    fallback = messages[-1].content
    return " ".join(part if isinstance(part, str) else part.get("text", "") for part in fallback) if isinstance(fallback, list) else fallback


DATA_KEYWORDS = {"score", "smape", "mape", "mase", "rmse", "rmsse", "wape", "mae",
                  "hyperparameter", "chart", "plot", "compare", "bar", "line",
                  "how many", "what is the", "difference", "lowest", "highest"}


def rewrite_query(user_input: str) -> str:
    """Rewrite user query with routing prefix for better agent selection.

    For clear questions (matching topic keywords), applies a fast rule-based prefix
    instead of an LLM call. Only uses LLM rewriting for ambiguous queries.

    Args:
        user_input: The original user question.

    Returns:
        The rewritten query string with routing prefix.
    """
    lower_input = user_input.lower()
    topic_keywords = INPUT_GUARDRAILS['topic_keywords']
    has_topic_keyword = any(kw in lower_input for kw in topic_keywords)

    # Fast path: if the question clearly matches known keywords, add prefix without LLM
    if has_topic_keyword:
        has_data_keyword = any(kw in lower_input for kw in DATA_KEYWORDS)
        if has_data_keyword:
            prefix = "[DATA QUESTION] "
        else:
            prefix = "[KNOWLEDGE BASE QUESTION] "
        rewritten = prefix + user_input
        logger.info(f"query_rewrite (fast) | original: {user_input} | rewritten: {rewritten}")
        return rewritten

    # Slow path: ambiguous question — use LLM rewriting
    rewrite_prompt = QUERY_REWRITE_PROMPT.format(user_input=user_input)
    rewritten = llm_rag.invoke(rewrite_prompt).content.strip()
    logger.info(f"query_rewrite (llm) | original: {user_input} | rewritten: {rewritten}")
    return rewritten