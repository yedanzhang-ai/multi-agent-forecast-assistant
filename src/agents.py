"""Agent factory module for the Forecasting Assistant.

Builds a LangGraph multi-agent supervisor with RAG and SQL specialist agents.
"""

from langchain.agents import create_agent
from langgraph_supervisor import create_supervisor
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from config import llm_supervisor, llm_rag, llm_coder
from tools import AgentTools
from prompts import RAG_AGENT_PROMPT, SQL_AGENT_PROMPT, SUPERVISOR_PROMPT


class AgentFactory:
    """Factory that creates and wires the multi-agent supervisor graph."""

    @staticmethod
    def create_agents() -> CompiledStateGraph:
        """Create a compiled LangGraph supervisor with RAG and SQL agents.

        Returns:
            Compiled LangGraph supervisor with memory checkpointer.
        """
        agent_tools = AgentTools()
        rag_agent = create_agent(
            model = llm_rag,
            tools = [agent_tools.create_rag_tool()],
            system_prompt=RAG_AGENT_PROMPT,
            name = 'rag_agent'      
        )
        
        sql_agent = create_agent(
            model=llm_coder,
            tools=[agent_tools.create_sql_tool(), agent_tools.create_computation_tool(), agent_tools.create_viz_tool()],
            system_prompt=SQL_AGENT_PROMPT,
            name = 'sql_agent'
        )
        
        supervisor = create_supervisor(
            agents = [rag_agent, sql_agent],
            model = llm_supervisor,
            prompt = SUPERVISOR_PROMPT,
            output_model = 'full'
        ).compile(checkpointer = MemorySaver())
        
        return supervisor