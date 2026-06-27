#!/usr/bin/env python3
"""
Finance Multi-Agent System v0.5
Master + News + Risk + Reviewer (Gemini Flash)
Ollama LLM | NewsAPI | Plaid-format portfolios | Gemini Quality Gate
"""

import os, sys, time
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

from llmClient import OllamaClient
from geminiClient import GeminiClient
from newsAgent import NewsAgent
from riskProfileAgent import RiskProfileAgent
from reviewerAgent import ReviewerAgent
from masterAgent import MasterAgent
from mockPortfolios import MOCK_USERS, list_users

console = Console()


def print_banner():
    console.print(
        """
╔═══════════════════════════════════════════════════════════╗
║        Finance Multi-Agent System v0.5                    ║
║        Master + News + Risk + Reviewer (Gemini)           ║
║        Ollama + NewsAPI + Plaid + Gemini Flash             ║
╚═══════════════════════════════════════════════════════════╝
    """,
        style="bold cyan",
    )


def check_prerequisites(llm_client, news_api_key, gemini_client):
    ok = True

    console.print("  Checking Ollama...", end=" ")
    if llm_client.is_available():
        console.print("✓ Connected", style="bold green")
    else:
        console.print("✗ Not available", style="bold red")
        ok = False

    console.print("  Checking NewsAPI key...", end=" ")
    if news_api_key and news_api_key != "your_api_key_here":
        console.print(f"✓ Set ({news_api_key[:8]}...)", style="bold green")
    else:
        console.print("✗ Not set", style="bold red")
        ok = False

    console.print("  Checking Gemini API...", end=" ")
    if gemini_client:
        try:
            if gemini_client.is_available():
                console.print("✓ Connected (Gemini Flash)", style="bold green")
            else:
                console.print(
                    "✗ Key invalid — reviewer will use Ollama fallback",
                    style="bold yellow",
                )
        except Exception:
            console.print(
                "✗ Failed — reviewer will use Ollama fallback", style="bold yellow"
            )
    else:
        console.print("⚠ No key set — reviewer will use Ollama", style="bold yellow")

    return ok


def show_users():
    table = Table(
        title="Available User Profiles", show_header=True, header_style="bold cyan"
    )
    table.add_column("User ID", style="cyan")
    table.add_column("Name")
    table.add_column("Age", justify="right")
    table.add_column("Portfolio Value", justify="right", style="green")
    for u in list_users():
        table.add_row(u["id"], u["name"], str(u["age"]), f"${u['value']:,}")
    console.print(table)


def print_help():
    console.print(
        """
[bold]Commands:[/bold]
  [cyan]users[/cyan]                   List all available user profiles
  [cyan]user <id>[/cyan]               Load a user (e.g., 'user usr_001')
  [cyan]user status[/cyan]             Show loaded user
  [cyan]debug <query>[/cyan]           Show routing + review details
  [cyan]help[/cyan]                    Show this help
  [cyan]quit[/cyan]                    Exit

[bold]Example Queries:[/bold]
  What's happening with Tesla stock?
  How risky is my portfolio?
  Analyze my holdings
  Am I diversified enough?

[bold]Architecture:[/bold]
  User → Master (Ollama) → Slave Agent (Ollama) → Reviewer (Gemini Flash) → User
"""
    )


def main():
    load_dotenv()
    print_banner()
    console.print("[bold]Starting up...[/bold]\n")

    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    news_api_key = os.getenv("NEWSAPI_KEY", "")
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")

    # Initialize LLM clients
    llm_client = OllamaClient(base_url=ollama_url, model=ollama_model)

    gemini_client = None
    if gemini_api_key and gemini_api_key != "your_gemini_key_here":
        gemini_client = GeminiClient(api_key=gemini_api_key)

    if not check_prerequisites(llm_client, news_api_key, gemini_client):
        console.print("\n[bold red]Fix the above issues and try again.[/bold red]")
        sys.exit(1)

    # Initialize agents
    console.print("\n  Initializing agents...", end=" ")
    news_agent = NewsAgent(llm_client=llm_client, news_api_key=news_api_key)
    risk_agent = RiskProfileAgent(llm_client=llm_client)
    reviewer = ReviewerAgent(
        gemini_client=gemini_client,
        ollama_client=llm_client,  # Fallback
    )
    master_agent = MasterAgent(
        llm_client=llm_client,
        news_agent=news_agent,
        risk_agent=risk_agent,
        reviewer=reviewer,
    )
    console.print("✓ Ready", style="bold green")

    console.print(f"\n  Agents Model: [cyan]{ollama_model}[/cyan]")
    console.print(f"  Reviewer Model: [cyan]{reviewer.get_backend_name()}[/cyan]")
    console.print(
        f"  Agents: [cyan]Master[/cyan] → [yellow]News[/yellow], [magenta]Risk[/magenta]"
    )
    console.print(
        f"  Quality Gate: [green]Reviewer ({reviewer.get_backend_name()})[/green]"
    )
    console.print(
        f"\n[dim]Type 'help' for commands. Load a user: 'users' then 'user usr_001'[/dim]\n"
    )

    current_user = None

    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                console.print("\n[dim]Goodbye![/dim]")
                break
            if user_input.lower() == "help":
                print_help()
                continue
            if user_input.lower() == "users":
                show_users()
                continue

            # ── User commands ──
            if user_input.lower().startswith("user"):
                parts = user_input.split()
                if len(parts) >= 2:
                    if parts[1].lower() == "status":
                        if current_user:
                            u = current_user["user"]
                            val = current_user["plaid_response"]["accounts"][0][
                                "balances"
                            ]["current"]
                            console.print(
                                f"  Loaded: [bold cyan]{u['name']}[/bold cyan] ({u['user_id']}) | Age: {u['age']} | Portfolio: ${val:,}"
                            )
                        else:
                            console.print("  [dim]No user loaded.[/dim]")
                        continue
                    uid = parts[1]
                    if uid in MOCK_USERS:
                        current_user = MOCK_USERS[uid]
                        master_agent.set_user(current_user)
                        u = current_user["user"]
                        val = current_user["plaid_response"]["accounts"][0]["balances"][
                            "current"
                        ]
                        n = len(current_user["plaid_response"]["holdings"])
                        console.print(
                            f"  ✓ Loaded [bold cyan]{u['name']}[/bold cyan] | Age: {u['age']} | ${val:,} | {n} holdings\n"
                        )
                    else:
                        console.print(
                            f"  [red]User '{uid}' not found. Type 'users' to see profiles.[/red]"
                        )
                    continue
                console.print("  [dim]Usage: user <id> | user status[/dim]")
                continue

            # ── Debug mode ──
            debug = False
            query = user_input
            if user_input.lower().startswith("debug "):
                debug = True
                query = user_input[6:].strip()

            # ── Execute ──
            console.print()
            with console.status("[bold cyan]Thinking...[/bold cyan]", spinner="dots"):
                start_time = time.time()
                result = master_agent.execute({"query": query})
                elapsed = time.time() - start_time

            # ── Display response ──
            if result["success"]:
                console.print(
                    Panel(
                        Markdown(result["output"]),
                        title="[bold cyan]Finance Agent[/bold cyan]",
                        border_style="cyan",
                        padding=(1, 2),
                    )
                )
            else:
                console.print(
                    Panel(
                        result["output"],
                        title="[bold red]Error[/bold red]",
                        border_style="red",
                        padding=(1, 2),
                    )
                )

            # ── Review status ──
            meta = result.get("metadata", {})
            review_passed = meta.get("review_passed")
            attempts = meta.get("attempts", 0)
            review_data = meta.get("review", {})

            # Get reviewer backend from first attempt
            reviewer_backend = ""
            for att_data in review_data.values():
                if isinstance(att_data, dict) and "backend" in att_data:
                    reviewer_backend = f" via {att_data['backend']}"
                    break

            if review_passed is True:
                console.print(
                    f"  [green]✓ Passed review{reviewer_backend}[/green] (attempt {attempts})"
                )
            elif review_passed is False:
                console.print(
                    f"  [yellow]⚠ Review warnings attached{reviewer_backend}[/yellow] (after {attempts} attempts)"
                )

            # ── Debug output ──
            if debug:
                slave_meta = meta.get("slave_metadata", {})
                lines = [
                    f"Intent: {meta.get('intent', 'N/A')}",
                    f"Classification: {meta.get('classification', 'N/A')}",
                ]

                if "risk_score" in slave_meta:
                    lines.append(
                        f"Risk Score: {slave_meta['risk_score']}/100 → {slave_meta['risk_level']}"
                    )
                    breakdown = slave_meta.get("scoring_breakdown", {})
                    if "factors" in breakdown:
                        lines.append(f"Factors: {breakdown['factors']}")
                    if "sector_breakdown" in breakdown:
                        lines.append(f"Sectors: {breakdown['sector_breakdown']}")

                if "search_query" in slave_meta:
                    lines.append(f"Search: {slave_meta.get('search_query')}")
                    lines.append(f"Articles: {slave_meta.get('articles_analyzed', 0)}")

                lines.append("")
                lines.append(f"Review Passed: {meta.get('review_passed', 'N/A')}")
                lines.append(f"Review Attempts: {meta.get('attempts', 'N/A')}")

                for attempt_key, attempt_data in review_data.items():
                    if not isinstance(attempt_data, dict):
                        continue
                    backend = attempt_data.get("backend", "unknown")
                    lines.append(
                        f"  {attempt_key}: {attempt_data.get('verdict', 'N/A')} ({backend})"
                    )
                    checks = attempt_data.get("checks", {})
                    for check_name, check_data in checks.items():
                        if isinstance(check_data, dict):
                            status = "✓" if check_data.get("pass", True) else "✗"
                            detail = check_data.get("detail", "")
                            lines.append(f"    {status} {check_name}: {detail}")
                    if attempt_data.get("feedback"):
                        lines.append(f"    Feedback: {attempt_data['feedback']}")

                lines.append(f"\nTime: {elapsed:.1f}s")

                console.print(
                    Panel(
                        "\n".join(lines),
                        title="[bold yellow]Debug[/bold yellow]",
                        border_style="yellow",
                        padding=(1, 2),
                    )
                )

            console.print(f"[dim]({elapsed:.1f}s)[/dim]\n")

        except KeyboardInterrupt:
            console.print("\n\n[dim]Goodbye![/dim]")
            break
        except Exception as e:
            console.print(f"\n[bold red]Error:[/bold red] {e}\n")


if __name__ == "__main__":
    main()
