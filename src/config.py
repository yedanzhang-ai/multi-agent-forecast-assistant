"""Configuration module for the Forecasting Assistant.

Loads settings from config.yaml and initializes shared resources (LLM, logger, constants).
"""

import logging
import yaml
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load YAML config
with open(PROJECT_ROOT / "config.yaml", "r") as f:
      cfg = yaml.safe_load(f)

# LLM
llm_supervisor = ChatOpenAI(
      model=cfg["llm"]['llm_supervisor']["model"],
      temperature=None,
      reasoning_effort=cfg['llm']['llm_supervisor']['reasoning_effort']
  )

llm_rag = ChatOpenAI(
      model=cfg["llm"]['llm_rag']["model"],
      temperature=None,
    #  reasoning_effort=cfg['llm']['llm_rag']['reasoning_effort']
  )

llm_coder = ChatOpenAI(
      model=cfg["llm"]['llm_coder']["model"],
      temperature=None,
      reasoning_effort=cfg['llm']['llm_coder']['reasoning_effort']
  )

# Tool call limiter
tool_call_counter = {"count": 0, "max": cfg["tool_call_counter"]["max"]}

# Logging
logging.basicConfig(
      filename=str(PROJECT_ROOT / cfg["logging"]["filename"]),
      level=getattr(logging, cfg["logging"]["level"]),
      format=cfg["logging"]["format"]
  )
logger = logging.getLogger(__name__)
LOG_PATTERN = cfg["logging"]["log_pattern"]

# PII patterns
PII_PATTERNS = cfg["pii_patterns"]

# Guardrails config
INPUT_GUARDRAILS = cfg["input_guardrails"]
OUTPUT_GUARDRAILS = cfg["output_guardrails"]

# Paths
PATHS = {key: str(PROJECT_ROOT / value) for key, value in cfg["paths"].items()}