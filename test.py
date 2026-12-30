"""Manual multi-turn demo runner to test ChatOpenAI replies, MemorySaver UUID, and LangSmith traces."""

from graph import DemoMessage, respond
from llm import is_llm_configured
from products import Scenario, get_demo_customer


def run_demo() -> None:
    customer = get_demo_customer("bank-ana")  # Ana Silva (Prime Demo, opt-in=True)
    use_llm = is_llm_configured()
    thread_id: str | None = None

    sample_turns = [
        ("Oi, tudo bem?", "demo-cdb"),
        ("Quanto rende investir R$ 5.000 por 180 dias?", "demo-cdb"),
        ("Obrigado, ficou tudo claro!", "demo-cdb"),
    ]

    print(
        f"Cliente: {customer['name']} | Tier: {customer['tier']} | "
        f"Opt-in: {customer['marketing_opt_in']} | LLM: {'openai' if use_llm else 'deterministic'}"
    )
    print("-" * 70)

    for turn, (message, product_id) in enumerate(sample_turns, start=1):
        payload = DemoMessage(
            message=message,
            language="pt-BR",
            product_id=product_id,
            scenario=Scenario(amount=5000, days=180, assumed_tax_rate=0.0, needs_daily_liquidity=True),
            thread_id=thread_id,
            customer_id=customer["id"],
        )
        result = respond(payload, use_llm=use_llm, thread_id=thread_id, customer=customer)
        thread_id = result["thread_id"]
        print(f"Turno {turn} | Usuario: {message}")
        print(f"  thread_id  : {thread_id}")
        print(f"  intent     : {result['intent']} (mode={result['mode']})")
        print(f"  handoff    : {result['handoff']} (queue={result['queue']})")
        if result.get("simulation"):
            print(f"  simulation : R$ {result['simulation'].estimated_net_total}")
        if result.get("upsell_offer"):
            print(f"  upsell     : {result['upsell_offer']}")
        print(f"  reply      : {result['reply']}")
        print("-" * 70)


if __name__ == "__main__":
    run_demo()
