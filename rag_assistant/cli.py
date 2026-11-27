"""Ask questions from the terminal:  python -m rag_assistant.cli"""

from .graph import ask, default_app


def main() -> None:
    app = default_app()
    print("Ask a question about your documents (empty line to quit).")
    while True:
        q = input("\nYou: ").strip()
        if not q:
            break
        result = ask(app, q)
        print(f"\nAssistant: {result['answer']}")
        if result.get("sources"):
            print("Sources: " + ", ".join(result["sources"]))
        print("Agent path: " + " -> ".join(result["steps"]))


if __name__ == "__main__":
    main()
