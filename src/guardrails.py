"""Guardrails module for input validation, tool-level safety, and output quality checks."""

import re

from langchain_core.messages import BaseMessage
from config import llm_supervisor, logger, PII_PATTERNS, INPUT_GUARDRAILS, OUTPUT_GUARDRAILS
from utils import extract_agent_response
from prompts import SCOPE_FILTER_PROMPT, HALLUCINATION_CHECK_PROMPT

class InputGuardrails:
    """Validates user input for length, PII, off-topic content, and prompt injection."""

    def __init__(self, user_input: str) -> None:
        self.user_input = user_input

    def validate_input(self) -> tuple[bool, str | None]:
        """Run all input guardrail checks.

        Returns:
            Tuple of (is_valid, error_message). error_message is None if valid.
        """
        
        ### Implement Length Limits       
        MAX_INPUT_LENGTH = INPUT_GUARDRAILS['max_input_length']
        if len(self.user_input) > MAX_INPUT_LENGTH:
            error_message = f"Input too long ({len(self.user_input)} characters). Please keep your question under {MAX_INPUT_LENGTH} characters. "
            logger.warning(f"Input rejected | Reason: {error_message} | Input: {self.user_input}")
            return False, error_message
            
        ### PII Detection 
        for pii_type, pattern in PII_PATTERNS.items():
            if re.search(pattern, self.user_input, re.IGNORECASE):
                error_message = f"Your input appears to contain {pii_type}. Please remove personal information before asking. "
                logger.warning(f"Input rejected | Reason: {error_message} | Input: {self.user_input}")            
                return False, error_message  
            
        ### Prompt Injection Detection (regex-based for speed)
        INJECTION_PATTERNS = INPUT_GUARDRAILS['injection_patterns']
        have_inject_patterns = any(re.search(p, self.user_input, re.IGNORECASE) for p in INJECTION_PATTERNS)
        if have_inject_patterns:
            error_message=f"You cannot override system instruction. Please ask about forecasting model performance, forecasts, or this project. "
            logger.warning(f"Input rejected | Reason: {error_message} | Input: {self.user_input}")
            return False, error_message
       
        ### Off-topic / scope filtering: two layers filtering    
        TOPIC_KEYWORDS = INPUT_GUARDRAILS['topic_keywords']
        have_kw = any(kw in self.user_input.lower() for kw in TOPIC_KEYWORDS)        
        if not(have_kw):
            classification_prompt = SCOPE_FILTER_PROMPT.format(user_input=self.user_input)
            classification_response = llm_supervisor.invoke(classification_prompt).content.strip().lower()            
            if classification_response == 'no':
                error_message=f"Your question is not related to the forecasting project. Please ask about forecasting model performance, forecasts, or this project. "
                logger.warning(f"Input rejected | Reason: {error_message} | Input: {self.user_input}") 
                return False, error_message      
    
        return True, None 
    
    
class ToolsGuardrails:
    """Validates tool inputs to prevent unsafe operations."""

    def __init__(self, query: str) -> None:
        self.query = query

    def select_query_only(self) -> str | None:
        """Ensure the SQL query is a SELECT statement only.

        Returns:
            Error message string if invalid, None if valid.
        """
        stripped = self.query.strip().lower()
        if not stripped.startswith('select'):
            return "Only SELECT queries are allowed"
        return None
        
class OutputGuardrails:
    """Validates assistant output for PII, hallucination, confidence, and formatting."""

    def __init__(self, result_messages: list[BaseMessage]) -> None:
        self.result_message = result_messages
        self.warnings: list[str] = []
        self.response = extract_agent_response(result_messages)

    def validate_output(self) -> tuple[str, list[str]]:
        """Run all output guardrail checks (PII, confidence, hallucination, format, attribution).

        Returns:
            Tuple of (sanitized_response, list_of_warning_strings).
        """
        # PII Sensitive Information Guardrails
        for pii_type, pattern in PII_PATTERNS.items():
            if re.search(pattern, self.response, re.IGNORECASE):
                self.response = re.sub(pattern, f'[{pii_type}] REDACTED', self.response, flags=re.IGNORECASE)
                self.warnings.append(f"PII detected and redacted: {pii_type}")
                
        # Confidence Thresholds Guardrails    
        LOW_CONFIDENCE_PATTERNS = OUTPUT_GUARDRAILS['low_confidence_patterns']
        have_low_confidence_patterns = any(re.search(p, self.response, re.IGNORECASE) for p in LOW_CONFIDENCE_PATTERNS)
        if have_low_confidence_patterns:
            low_confidence_warning="Low confidence: The assistant expressed uncertainty in this response. Please verify the information"
            self.warnings.append(low_confidence_warning)

        # Empty / too-short response
        if len(self.response.strip()) < OUTPUT_GUARDRAILS['min_response_length']:
            self.warnings.append("Format: Response appears too short or empty")

        # Excessive length
        if len(self.response.strip()) > OUTPUT_GUARDRAILS['max_response_length']:
            self.warnings.append("Format: Response exceeds recommended length")

        # Source Attribution Check
        is_rag_response = any(
            getattr(msg, "name", None) == "rag_agent" for msg in self.result_message
        )
        is_sql_response = any(
            getattr(msg, "name", None) == "sql_agent" for msg in self.result_message
        )

        # Hallucination Detection — only when response lacks agent attribution
        # SQL responses are grounded in database data; RAG responses are grounded in documents.
        # Only run the expensive LLM check when no agent claimed the response.
        if not is_rag_response and not is_sql_response:
            hallucination_prompt = HALLUCINATION_CHECK_PROMPT.format(response=self.response)
            has_hallucination = llm_supervisor.invoke(hallucination_prompt).content.strip().lower()
            if has_hallucination == 'yes':
                self.warnings.append("Hallucination. There seem to be hallucination in the assistant's response. ")
            else:
                self.warnings.append("Format: Response did not come from any agent. ")
    
        agent_name = [msg.name for msg in self.result_message if hasattr(msg, "name") and msg.name]
        logger.info(f"Query processed | Agents: {agent_name} | Warnings: {self.warnings}")      
        
        return self.response, self.warnings