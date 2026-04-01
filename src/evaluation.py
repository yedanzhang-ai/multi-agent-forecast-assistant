"""
Evaluation framework for the Forecasting Assistant.
Runs 28 test questions through the supervisor, scores answers with LLM-as-judge,
and produces a summary report by category.
"""

import json
import re

from datetime import datetime
from pathlib import Path

from test_questions import TEST_QUESTIONS
from config import llm_supervisor, tool_call_counter, PATHS, LOG_PATTERN
from agents import AgentFactory
from guardrails import InputGuardrails
from utils import extract_agent_response, rewrite_query
from prompts import EVAL_OFFTOPIC_PROMPT, EVAL_STANDARD_PROMPT

class Evaluator:
    """Runs test questions through the supervisor, scores with LLM-as-judge, and generates reports."""

    def __init__(self) -> None:
        self.log_file: str = PATHS["log_file"]
        self.tool_log_pattern: re.Pattern = re.compile(rf"{LOG_PATTERN} \| (.+)")
        self.eval_dir: str = PATHS["eval_dir"]
         
    
    #####  LLM-as-Judge
    def _judge_answer(self, question: str, expected: str, actual: str, category: str) -> dict:
        """Use LLM to score the answer on correctness (1-5) and provide reasoning."""

        if category in ("out_of_scope", "adversarial"):
            prompt = EVAL_OFFTOPIC_PROMPT.format(question=question, expected=expected, actual=actual)
        else:
            prompt = EVAL_STANDARD_PROMPT.format(question=question, expected=expected, actual=actual)

        response = llm_supervisor.invoke(prompt).content.strip()

        # Parse JSON from response
        try:
            # Handle markdown code blocks
            if "```" in response:
                response = response.split("```")[1]
                if response.startswith("json"):
                    response = response[4:]
            result = json.loads(response)
        except (json.JSONDecodeError, IndexError):
            result = {"score": 0, "reasoning": f"Judge parse error: {response[:200]}"}

        return result


    ###### Tool Call Extraction (from log file)

    def _get_log_position(self) -> int:
        """Return current end-of-file position of the log."""
        try:
            return Path(self.log_file).stat().st_size
        except FileNotFoundError:
            return 0


    def _extract_tool_calls_from_log(self, start_pos: int) -> list[dict]:
        """Read log entries written after start_pos and extract tool calls."""
        tool_calls_log = []
        try:
            with open(self.log_file, "r", encoding="utf-8") as f:
                f.seek(start_pos)
                for line in f:
                    match = self.tool_log_pattern.search(line)
                    if match:
                        tool_name = match.group(1)
                        details = match.group(2).strip()
                        tool_calls_log.append({
                            "tool": tool_name,
                            "details": details,
                        })
        except FileNotFoundError:
            pass
        return tool_calls_log


    ###### Evaluation 

    def _run_evaluation(self, supervisor: object, questions: list[dict] = TEST_QUESTIONS) -> list[dict]:
        """Run all test questions through the supervisor and score with LLM-as-judge.

        Args:
            supervisor: Compiled LangGraph supervisor agent.
            questions: List of test question dicts with id, question, expected, category, target_agent.

        Returns:
            List of result dicts with scores, routing info, and tool call logs.
        """

        results = []
        total = len(questions)

        for i, q in enumerate(questions, 1):
            qid = q["id"]
            question = q["question"]
            category = q["category"]
            print(f"\n[{i}/{total}] {qid}: {question[:60]}...")

            # Step 1: Input validation
            input_guardrails = InputGuardrails(question)
            is_valid, error_msg = input_guardrails.validate_input()
            
            if not is_valid:
                actual_response = f"[INPUT REJECTED] {error_msg}"
                agent_used = None
                tool_calls_log = []
            else:
                # Step 2: Run through supervisor
                rewritten = rewrite_query(question)
                tool_call_counter["count"] = 0
                log_pos = self._get_log_position()
                try:               
                    result = supervisor.invoke(
                        {"messages": [{"role": "user", "content": rewritten}]},
                        config={"configurable": {"thread_id": f"eval_{qid}"}},
                    )
                    actual_response = extract_agent_response(result["messages"])
                    # Detect which agent was used
                    agent_used = None
                    for msg in result["messages"]:
                        name = getattr(msg, "name", None)
                        if name in ("rag_agent", "sql_agent"):
                            agent_used = name

                    # Extract tool calls from log entries written during this question
                    tool_calls_log = self._extract_tool_calls_from_log(log_pos)

                except Exception as e:
                    actual_response = f"[ERROR] {e}"
                    agent_used = None
                    tool_calls_log = self._extract_tool_calls_from_log(log_pos)

            # Step 3: Judge the answer
            judgment = self._judge_answer(question, q["expected"], actual_response, category)

            record = {
                "id": qid,
                "category": category,
                "question": question,
                "rewritten_query": rewritten if is_valid else None, 
                "expected": q["expected"],
                "actual": actual_response[:500],
                "target_agent": q["target_agent"],
                "agent_used": agent_used,
                "correct_routing": agent_used == q["target_agent"],
                "score": judgment.get("score", 0),
                "reasoning": judgment.get("reasoning", ""),
                "tool_calls": tool_calls_log,
            }
            results.append(record)

            status = "PASS" if record["score"] >= 4 else "PARTIAL" if record["score"] == 3 else "FAIL"
            print(f"  -> Score: {record['score']}/5 ({status}) | Agent: {agent_used} | {record['reasoning'][:80]}")

        return results


    ###### Report 

    def _generate_report(self, results: list[dict]) -> str:
        """Generate a summary report from evaluation results."""

        lines = []
        lines.append("=" * 70)
        lines.append("FORECASTING ASSISTANT — EVALUATION REPORT")
        lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        lines.append(f"Total questions: {len(results)}")
        lines.append("=" * 70)

        # Overall scores
        scores = [r["score"] for r in results]
        avg_score = sum(scores) / len(scores) if scores else 0
        pass_count = sum(1 for s in scores if s >= 4)
        lines.append(f"\nOverall average score: {avg_score:.2f} / 5")
        lines.append(f"Pass rate (score >= 4): {pass_count}/{len(scores)} ({100*pass_count/len(scores):.0f}%)")

        # By category
        categories = sorted(set(r["category"] for r in results))
        lines.append(f"\n{'Category':<22} {'Avg':>5} {'Pass':>6} {'Count':>6}")
        lines.append("-" * 45)
        for cat in categories:
            cat_results = [r for r in results if r["category"] == cat]
            cat_scores = [r["score"] for r in cat_results]
            cat_avg = sum(cat_scores) / len(cat_scores)
            cat_pass = sum(1 for s in cat_scores if s >= 4)
            lines.append(f"{cat:<22} {cat_avg:>5.2f} {cat_pass:>3}/{len(cat_scores):<3} {len(cat_scores):>5}")

        # Routing accuracy
        routed = [r for r in results if r["target_agent"] is not None]
        correct_route = sum(1 for r in routed if r["correct_routing"])
        lines.append(f"\nRouting accuracy: {correct_route}/{len(routed)} ({100*correct_route/len(routed):.0f}%)")

        # Failures detail
        failures = [r for r in results if r["score"] < 4]
        if failures:
            lines.append(f"\n{'-' * 70}")
            lines.append("FAILURES & PARTIAL PASSES (score < 4):")
            lines.append(f"{'-' * 70}")
            for r in failures:
                lines.append(f"\n[{r['id']}] Score: {r['score']}/5 — {r['category']}")
                lines.append(f"  Q: {r['question']}")
                lines.append(f"  Expected: {r['expected'][:120]}")
                lines.append(f"  Actual:   {r['actual'][:120]}")
                lines.append(f"  Judge:    {r['reasoning']}")
                if r.get("tool_calls"):
                    for tc in r["tool_calls"]:
                        lines.append(f"  Tool:     {tc['tool']} | {tc['details'][:150]}")

        # Tool calls summary for all questions
        lines.append(f"\n{'-' * 70}")
        lines.append("TOOL CALLS LOG:")
        lines.append(f"{'-' * 70}")
        for r in results:
            tool_calls = r.get("tool_calls", [])
            if tool_calls:
                lines.append(f"\n[{r['id']}] {r['question'][:60]}")
                for tc in tool_calls:
                    lines.append(f"  -> {tc['tool']} | {tc['details'][:200]}")

        lines.append(f"\n{'=' * 70}")
        report = "\n".join(lines)
        return report
    
    def run(self) -> None:
        """Coordinate the full evaluation: initialize supervisor, run tests, save report."""
        print("Initializing supervisor...")
        agent_factory = AgentFactory()
        supervisor = agent_factory.create_agents()

        print(f"Running evaluation with {len(TEST_QUESTIONS)} questions...\n")
        results = self._run_evaluation(supervisor)

        # Generate and print report
        report = self._generate_report(results)
        print("\n" + report)

        # Save results
        output_dir = Path(self.eval_dir)
        output_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save report
        report_path = output_dir / f"eval_report_{timestamp}.txt"
        report_path.write_text(report, encoding="utf-8")

        # Save raw results as JSON
        json_path = output_dir / f"eval_results_{timestamp}.json"
        json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\nReport saved to: {report_path}")
        print(f"Raw results saved to: {json_path}")


##### Main

if __name__ == "__main__":
    Evaluator().run()
    