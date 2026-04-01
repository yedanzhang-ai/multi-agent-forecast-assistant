"""Tool factory module for the Forecasting Assistant.

Creates LangChain tools for RAG retrieval, SQL queries, computation, and visualization.
"""

import os
import sqlite3
import math
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from langchain_core.documents import Document
from langchain_core.tools import BaseTool
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import MarkdownNodeParser
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.tools import tool
from langchain_community.retrievers import BM25Retriever

from dotenv import load_dotenv
from config import tool_call_counter, logger, PATHS
from guardrails import ToolsGuardrails

load_dotenv()

class AgentTools:
    """Factory class that creates LangChain tools for the forecasting assistant.

    Each create_*_tool method returns a @tool-decorated function that can be
    passed directly to a LangChain/LangGraph agent.
    """

    def __init__(self) -> None:
        self.db_path = f"file:{PATHS['database']}?mode=ro"
        self.plots_dir = PATHS['plots']

    def _create_retriever(self, file_exts: str = 'md') -> tuple[BM25Retriever, Chroma]:
        """Build hybrid retriever (BM25 + semantic) from knowledge base.

        Args:
            file_exts: File extension to load from knowledge base directory.

        Returns:
            Tuple of (BM25Retriever, Chroma semantic retriever).
        """
        embed_model = OpenAIEmbeddings()
        persist_dir = f"{PATHS['chroma_db']}/{file_exts}"
        loader = SimpleDirectoryReader(PATHS["knowledge_base"], required_exts=[f'.{file_exts}'])
        data_loaded = loader.load_data()
        parser = MarkdownNodeParser()
        chunks = parser.get_nodes_from_documents(data_loaded)
        docs = [
            Document(
                page_content=chunk.get_content(),
                metadata={
                    "source": chunk.metadata.get("file_name", "unknown"),     
                    "section": chunk.metadata.get("header_path", "")
                }
            )
            for chunk in chunks
        ]

        if Path(persist_dir).exists():
            vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embed_model)
        else:
            vectorstore = Chroma.from_documents(docs, embedding=embed_model, persist_directory=persist_dir)

        bm25 = BM25Retriever.from_documents(docs, k=4)
        semantic = vectorstore.as_retriever(search_kwargs={'k': 4})
        return bm25, semantic
    
    def create_rag_tool(self) -> BaseTool:
        """Create a hybrid BM25 + semantic retrieval tool for the knowledge base."""
        bm25_retriever, semantic_retriever = self._create_retriever('md')
        @tool('rag_tool')
        def rag_tool(query: str) -> str:
            """Use this tool to search .md files to get relevant information before answering questions."""
            
            tool_call_counter["count"] += 1
            if tool_call_counter["count"] > tool_call_counter["max"]:
                return "Tool call limit reached. Please simplify your question. "
            
            bm25_results = bm25_retriever.invoke(query)
            semantic_results = semantic_retriever.invoke(query)
            seen = set()
            merged = []
            for doc in semantic_results + bm25_results:
                if doc.page_content not in seen:
                    seen.add(doc.page_content)
                    merged.append(doc)      
                    
            logger.info(f"rag_tool | query: {query} | results: {len(merged)}")      
                
            return "\n".join([
                f"[Source: {doc.metadata.get('source', 'unknown')}] {doc.page_content}"
                for doc in merged
            ])            
        return rag_tool
    
    def create_sql_tool(self) -> BaseTool:
        """Create a tool for executing SELECT queries against the forecast SQLite database."""

        @tool("sql_tool")
        def sql_tool(query: str) -> str:
            """Use this tool to execute SQL query against forecast SQLite database.
            Tables and columns:
            - model_performance: model_type, model_name, test_type, test_score, test_score_value
            - forecast: dept_id, store_id, date, actual, model_name, forecast_type, forecast
            - model_tuned_hp: model_type, model_name, param_name, param_value
            The query parameter should be a valid SQL SELECT statement    
            """
            
            tool_call_counter["count"] += 1
            if tool_call_counter["count"] > tool_call_counter["max"]:
                return "Tool call limit reached. Please simplify your question. "
            
            tools_guardrails = ToolsGuardrails(query)
            error = tools_guardrails.select_query_only()            
            if error:
                return error
            
            conn = sqlite3.connect(self.db_path, uri=True)
            cursor = conn.cursor()
            try:            
                logger.info(f"sql_tool | query: {query}")                
                cursor.execute(query)                       
                columns=[desc[0] for desc in cursor.description]
                rows = cursor.fetchall()
                if not rows:
                    return "Query returned no results. Check table and column values"
                result = ", ".join(columns) + "\n"
                result += "\n".join([", ".join(str(v) for v in row) for row in rows])                            
                return result
            except Exception as e:
                return f"SQL Error: {e}"            
            finally: conn.close()                 
        return sql_tool 
        
    def create_computation_tool(self) -> BaseTool:
        """Create a tool for safe arithmetic calculations on database results."""

        @tool("computation_tool")
        def computation_tool(expression: str) -> str:
            """Use this tool to do arithmetic calculations on the numbers retrieved from the database. 
            Only arithmetic operations are allowed. No file access or imports. 
            """
            tool_call_counter["count"] += 1
            if tool_call_counter["count"] > tool_call_counter["max"]:
                return "Tool call limit reached. Please simplify your question. "
            
            try:
                result = eval(expression, {"__builtins__": {}, "math": math})                
                logger.info(f"computation_tool | expression: {expression}")                
                return str(round(result, 4))
            except Exception as e:
                return f"Computation Error: {e}"
            
        return computation_tool 
    
    def create_viz_tool(self) -> BaseTool:
        """Create a tool for generating bar and line charts from SQL query results."""

        @tool ("viz_tool")
        def viz_tool(query: str, chart_type: str, title: str, x_label: str, y_label: str) -> str:
            """Use this tool to create a chart from SQL query results. 
            - query: valid SQL SELECT statement
            - chart_type: 'bar' or 'line'
            - title: chart title
            - x_label: x-axis label
            - y_label: y-axis label
            First column = x-axis, second column = y-axis
            For line charts with multiple lines, second+ columns are separate lines
            """
            tool_call_counter["count"] += 1
            if tool_call_counter["count"] > tool_call_counter["max"]:
                return "Tool call limit reached. Please simplify your question. "
            
            tools_guardrails = ToolsGuardrails(query)
            error = tools_guardrails.select_query_only()   
            if error:
                return error
            
            try: 
                conn = sqlite3.connect(self.db_path, uri=True)
                df = pd.read_sql_query(query, conn)
                
                logger.info(f"viz_tool | query: {query} | chart_type: {chart_type} | title: {title}")
                conn.close()
                
                if df.empty:
                    return "Query returned no data to plot"
                
                fig, ax = plt.subplots(figsize=(10, 6))                
                if chart_type == 'bar':
                    ax.bar(df.iloc[:, 0], df.iloc[:, 1])
                elif chart_type == 'line':
                    df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
                    df = df.sort_values(df.columns[0])
                    for col in df.columns[1:]:
                        ax.plot(df.iloc[:, 0], df[col], label=col)
                    ax.legend()
                ax.set_title(title)
                ax.set_xlabel(x_label)
                ax.set_ylabel(y_label)
                plt.xticks(rotation=45)
                plt.tight_layout()
                
                filepath=f"{self.plots_dir}/{title.replace(' ', '_')}.png"
                os.makedirs(self.plots_dir, exist_ok=True)
                plt.savefig(filepath)
                plt.close()                
                return filepath
            except Exception as e:
                return f"Visualization error: {e}"            
        return viz_tool