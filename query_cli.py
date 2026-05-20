import argparse
import logging
import os
import sys

os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"

import config as cfg
from doc_intelligence import DocumentIntelligence

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

_EXIT_WORDS = {"exit","quit","bye","goodbye","exot","exut","eixt","ext",":exit",":quit","q"}
_CONF_ICON  = {"HIGH":"✓","MEDIUM":"~","LOW":"?"}
_MAX_HISTORY = 10


def _print_result(result: dict, show_sources: bool = False):
    print()
    icon = _CONF_ICON.get(result["confidence"], "?")
    print(f"Answer [{result['confidence']}] {icon}:")
    for line in result["answer"].splitlines():
        print(f"  {line}")
    print()
    print(f"  {result['latency_ms']} ms  |  {result['chunks_used']} chunks  |  intent: {result['intent']}")
    if show_sources and result["sources"]:
        print()
        print("  Sources:")
        for i, s in enumerate(result["sources"], 1):
            bar = "█" * round(s["score"]*10) + "░" * (10-round(s["score"]*10))
            print(f"    [{i}] p{s['page']:>3}  {bar}  {s['score']:.3f}  {s['source']}")
            print(f"         {s['section'][:60]}")
    print()


def run_interactive(di: DocumentIntelligence):
    print()
    print("Document Intelligence CLI")
    print(f"  LLM  : {cfg.LLM_MODEL}")
    print(f"  Embed: {cfg.EMB_MODEL}")
    print()
    print("Commands: :sources  :think  :history  :clear  :help  :exit")
    print()

    show_sources = False
    thinking     = cfg.ENABLE_THINKING
    history:     list[dict] = []

    while True:
        try:
            raw = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not raw:
            continue

        if raw.lower() in _EXIT_WORDS:
            print("Goodbye.")
            break

        if raw == ":sources":
            show_sources = not show_sources
            print(f"  Sources: {'on' if show_sources else 'off'}")
            continue

        if raw == ":think":
            thinking = not thinking
            print(f"  Thinking: {'on' if thinking else 'off'}")
            continue

        if raw == ":history":
            if not history:
                print("  No conversation history yet.")
            else:
                print(f"  Last {len(history)//2} exchange(s):")
                for h in history[-4:]:
                    role = "You" if h["role"]=="user" else "Bot"
                    print(f"  {role}: {h['content'][:80]}")
            continue

        if raw == ":clear":
            history = []
            print("  Conversation history cleared.")
            continue

        if raw == ":help":
            print("  :sources   toggle source passages")
            print("  :think     toggle extended thinking")
            print("  :history   show recent conversation")
            print("  :clear     clear conversation history")
            print("  :exit      quit")
            continue

        if raw.startswith(":"):
            print(f"  Unknown command: {raw}")
            continue

        print("  Searching...")
        try:
            result = di.ask(raw, history=history, thinking=thinking)
            _print_result(result, show_sources=show_sources)

            if result["intent"] != "smalltalk":
                history.append({"role": "user",      "content": raw})
                history.append({"role": "assistant",  "content": result["answer"][:500]})
                if len(history) > _MAX_HISTORY * 2:
                    history = history[-(  _MAX_HISTORY * 2):]

        except Exception as e:
            print(f"  Error: {e}")


def run_single(di: DocumentIntelligence, question: str, sources: bool) -> int:
    result = di.ask(question)
    _print_result(result, show_sources=sources)
    return 0 if result["confidence"] != "LOW" else 1


def main():
    parser = argparse.ArgumentParser(description="Document Intelligence CLI")
    parser.add_argument("-q", "--question", help="Single question (non-interactive)")
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()

    di = DocumentIntelligence()
    try:
        if args.question:
            sys.exit(run_single(di, args.question, args.sources))
        else:
            run_interactive(di)
    finally:
        di.close()


if __name__ == "__main__":
    main()
