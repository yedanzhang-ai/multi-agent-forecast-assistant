"""Streamlit chat interface for the Forecasting Assistant."""

import streamlit as st
import re
import uuid
from agents import AgentFactory
from config import tool_call_counter, logger, PATHS
from guardrails import InputGuardrails, OutputGuardrails
from utils import rewrite_query

CHART_PATH_PATTERN = re.compile(rf"({re.escape(PATHS['plots'])}[^\s\"']+\.png)")


def _get_current_turn_messages(messages: list) -> list:
    """Return only the messages from the current turn (from last user message onward)."""
    for i in range(len(messages) - 1, -1, -1):
        if getattr(messages[i], "type", "") == "human":
            return messages[i:]
    return messages


def _extract_chart_paths(messages: list) -> list[str]:
    """Extract deduplicated chart file paths from message contents."""
    paths = []
    for msg in messages:
        content = getattr(msg, "content", "")
        if isinstance(content, str):
            paths.extend(CHART_PATH_PATTERN.findall(content))
    return list(dict.fromkeys(paths))


def _display_response(response: str, chart_paths: list[str]) -> None:
    """Display charts and text response, stripping file paths from text."""
    for path in chart_paths:
        response = response.replace(path, "")

    for path in chart_paths:
        st.image(path)
    st.markdown(response)

    if chart_paths:
        st.session_state.messages.append({"role": "assistant", "content": response, "images": chart_paths})
    else:
        st.session_state.messages.append({"role": "assistant", "content": response})


def main() -> None:
    """Main Streamlit app: initializes supervisor, handles chat input, applies guardrails."""
    @st.cache_resource
    def get_supervisor():
        return AgentFactory().create_agents()

    supervisor = get_supervisor()

    st.title("Forecasting Assistant")

    if st.sidebar.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for image_path in msg.get("images", []):
                st.image(image_path)

    if user_input := st.chat_input("Ask a question..."):
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})

        input_guardrails = InputGuardrails(user_input)
        is_valid, error_msg = input_guardrails.validate_input()

        if not is_valid:
            with st.chat_message("assistant"):
                st.warning(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
        else:
            tool_call_counter["count"] = 0
            rewritten = rewrite_query(user_input)
            try:
                result = supervisor.invoke(
                    {"messages": [{"role": "user", "content": rewritten}]},
                    config={"configurable": {"thread_id": st.session_state.thread_id}}
                )
                current_msgs = _get_current_turn_messages(result["messages"])
                output_guardrails = OutputGuardrails(current_msgs)
                response, warnings = output_guardrails.validate_output()
                chart_paths = _extract_chart_paths(current_msgs)

                with st.chat_message("assistant"):
                    if warnings:
                        for w in warnings:
                            st.warning(w)
                        with st.expander("Show response anyway"):
                            _display_response(response, chart_paths)
                    else:
                        _display_response(response, chart_paths)
            except Exception as e:
                logger.error(f"Supervisor error | Input: {user_input} | Error: {e}", exc_info=True)
                with st.chat_message("assistant"):
                    error_msg = f"Sorry, something went wrong: {e}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})


if __name__ == "__main__":
    main()
