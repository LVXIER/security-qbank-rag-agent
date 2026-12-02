"""阶段 5：Agent trace 查看器（离线调试用，不加载检索模型）。

用法（在 pythonProject 目录下）：
    python show_agent_trace.py
    python show_agent_trace.py data/agent_eval/phase2_traces.jsonl --limit 3
    python show_agent_trace.py --query 冲突
    python show_agent_trace.py --json --limit 1
"""

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
for _p in (BASE, BASE / "webui"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from webui.agent.trace import load_traces  # noqa: E402

DEFAULT_TRACE = BASE / "data" / "agent_eval" / "generalization" / "agent_traces.jsonl"

ACTION_LABELS = {
    "route": "路由",
    "tool_call": "工具",
    "verify": "校验",
    "synthesize": "综合",
    "fallback": "回退",
    "clarify": "澄清",
}


def _short(text, limit=90):
    text = (text or "").replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def print_trace(index, trace, show_answer=False):
    print("=" * 78)
    print(f"[{index}] {trace.trace_id}")
    print(f"query   : {trace.query}")
    print(f"intent  : {trace.intent.value}")
    print(f"latency : {trace.total_latency_ms} ms")
    print(f"fallback: {'yes' if trace.fallback_used else 'no'}")
    print("-" * 78)
    print(f"{'#':>2}  {'action':<10} {'tool':<20} {'latency':>8}  summary")
    for step in trace.steps:
        tool = step.tool.value if step.tool else "-"
        error = f" [ERROR {step.error.code}]" if step.error else ""
        print(
            f"{step.step_id:>2}  {ACTION_LABELS.get(step.action, step.action):<10} "
            f"{tool:<20} {step.latency_ms:>6} ms  "
            f"{_short(step.observation_summary)}{error}"
        )
        if step.arguments:
            print(f"    args: {_short(json.dumps(step.arguments, ensure_ascii=False), 120)}")
    if show_answer:
        print("-" * 78)
        print("answer  : " + _short(trace.final_answer, 500))
        print(f"citations: {len(trace.citations)}")
    print()


def main():
    parser = argparse.ArgumentParser(description="查看 Agent JSONL trace")
    parser.add_argument("path", nargs="?", default=str(DEFAULT_TRACE))
    parser.add_argument("--limit", type=int, default=0, help="最多显示多少条，0 为全部")
    parser.add_argument("--query", default="", help="按 query 子串过滤")
    parser.add_argument("--show-answer", action="store_true", help="附带最终答案预览")
    parser.add_argument("--json", action="store_true", help="原样输出 JSON")
    args = parser.parse_args()

    traces = load_traces(args.path)
    if args.query:
        traces = [trace for trace in traces if args.query in trace.query]
    if args.limit:
        traces = traces[: args.limit]
    if not traces:
        raise SystemExit(f"没有匹配的 trace: {args.path}")

    if args.json:
        for trace in traces:
            print(trace.model_dump_json())
        return

    print(f"{len(traces)} trace(s) from {args.path}")
    for index, trace in enumerate(traces, start=1):
        print_trace(index, trace, show_answer=args.show_answer)


if __name__ == "__main__":
    main()
