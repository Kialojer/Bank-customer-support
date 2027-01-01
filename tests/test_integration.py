"""25 Integration tests: real FastAPI + compiled LangGraph + MemorySaver + ChatOpenAI + LGPD LangSmith."""

import os
import unittest
from copy import deepcopy
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

import graph
import llm
import main
import products


class FinancialCalculatorTests(unittest.TestCase):
    """Deterministic banking math and product filter checks."""

    def test_01_cdb_full_year_calculation(self):
        result = products.simulate(
            products.PRODUCTS["demo-cdb"],
            products.Scenario(amount=1000, days=365, assumed_tax_rate=0.20),
        )
        self.assertEqual(result.estimated_net_total, 1096.0)
        self.assertTrue(result.matches_filters)

    def test_02_locked_offer_has_no_withdrawal_estimate(self):
        result = products.simulate(products.PRODUCTS["demo-lca"], products.Scenario(days=180))
        self.assertIsNone(result.estimated_net_total)
        self.assertIn("locked_at_requested_date", result.reasons)

    def test_03_maturity_boundaries(self):
        for days, allowed in [(179, False), (180, True), (181, False)]:
            with self.subTest(days=days):
                result = products.simulate(
                    products.PRODUCTS["demo-lci"],
                    products.Scenario(days=days, needs_daily_liquidity=False),
                )
                self.assertEqual(result.matches_filters, allowed)

    def test_04_liquidity_filter_is_independent_of_calculation(self):
        result = products.simulate(products.PRODUCTS["demo-lci"], products.Scenario(days=180))
        self.assertIsNotNone(result.estimated_net_total)
        self.assertFalse(result.matches_filters)
        self.assertIn("no_daily_liquidity", result.reasons)

    def test_05_below_minimum_returns_none(self):
        result = products.simulate(products.PRODUCTS["demo-cdb"], products.Scenario(amount=10))
        self.assertIsNone(result.estimated_net_total)
        self.assertIn("below_minimum", result.reasons)


class GraphRoutingAndMemoryTests(unittest.TestCase):
    """Real compiled LangGraph routing, multi-turn UUID memory, and state isolation."""

    def setUp(self):
        graph.cached_offer.cache_clear()
        self._env = patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "",
                "USE_OPENAI": "false",
                "LANGSMITH_API_KEY": "",
                "LANGFUSE_PUBLIC_KEY": "",
                "LANGFUSE_SECRET_KEY": "",
            },
        )
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_06_invalid_pydantic_payloads(self):
        for data in [
            {"message": " "},
            {"message": "Hi", "language": "fa"},
            {"message": "Hi", "product_id": "real-bank"},
            {"message": "Hi", "extra_field": "nope"},
        ]:
            with self.subTest(data=data), self.assertRaises(ValidationError):
                graph.DemoMessage(**data)

    def test_07_bilingual_routes(self):
        cases = [
            ("pt-BR", "Ola", "greeting"),
            ("en", "Hello", "greeting"),
            ("pt-BR", "Quanto rende?", "simulate"),
            ("en", "How much will it return?", "simulate"),
            ("pt-BR", "Explique este produto", "explain"),
            ("en", "Explain this product", "explain"),
            ("pt-BR", "Tem alguma oferta?", "offer"),
            ("en", "Do you have any offers?", "offer"),
        ]
        for language, message, intent in cases:
            with self.subTest(language=language, message=message):
                res = graph.respond(graph.DemoMessage(message=message, language=language))
                self.assertEqual(res["intent"], intent)
                self.assertEqual(res["mode"], "demo")
                self.assertFalse(res["handoff"])

    def test_08_support_has_priority_and_never_calls_llm(self):
        with patch.object(llm, "explain_with_openai") as provider:
            res = graph.respond(
                graph.DemoMessage(message="Human support, calculate return", language="en"),
                use_llm=True,
            )
        self.assertEqual(res["intent"], "support")
        self.assertTrue(res["handoff"])
        self.assertEqual(res["queue"], "bank_support_demo")
        self.assertIn("No transfer was made", res["reply"])
        provider.assert_not_called()

    def test_09_multi_turn_uuid_memory_and_no_simulation_leak(self):
        r1 = graph.respond(graph.DemoMessage(message="How much?", language="en"))
        r2 = graph.respond(
            graph.DemoMessage(message="Hello", language="en"),
            thread_id=r1["thread_id"],
        )
        self.assertEqual(r1["thread_id"], r2["thread_id"])
        self.assertIsNotNone(r1["simulation"])
        self.assertIsNone(r2["simulation"])
        self.assertGreaterEqual(len(r2["messages"]), 4)

    def test_10_no_cross_turn_handoff_leak(self):
        r1 = graph.respond(graph.DemoMessage(message="Preciso de atendente", language="pt-BR"))
        r2 = graph.respond(
            graph.DemoMessage(message="Quanto rende?", language="pt-BR"),
            thread_id=r1["thread_id"],
        )
        self.assertTrue(r1["handoff"])
        self.assertFalse(r2["handoff"])
        self.assertIsNone(r2["queue"])

    def test_11_cache_version_and_bound(self):
        graph.cached_offer(("real_estate",), "v1")
        graph.cached_offer(("real_estate",), "v2")
        self.assertEqual(graph.cached_offer.cache_info().misses, 2)
        for idx in range(40):
            graph.cached_offer((), str(idx))
        self.assertEqual(graph.cached_offer.cache_info().currsize, 32)


class ChatOpenAIAndFallbackTests(unittest.TestCase):
    """ChatOpenAI (langchain-openai), OPENAI_BASE_URL, privacy store=False, and deterministic fallbacks."""

    def _mock_chat(self, text: str):
        mock = MagicMock()
        mock.invoke.return_value = MagicMock(content=text)
        return mock

    def test_12_opt_in_explanation_calls_chat_openai(self):
        mock_chat = self._mock_chat("Explained clearly in English.")
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-test-only", "OPENAI_MODEL": "gpt-6-luna", "OPENAI_BASE_URL": ""},
        ), patch.object(llm, "ChatOpenAI", return_value=mock_chat) as chat_cls:
            res = graph.respond(graph.DemoMessage(message="Explain this product", language="en"), use_llm=True)
        self.assertEqual(res["mode"], "openai")
        self.assertEqual(res["reply"], "Explained clearly in English.")
        self.assertIs(chat_cls.call_args.kwargs["store"], False)
        self.assertEqual(chat_cls.call_args.kwargs["reasoning_effort"], "none")

    def test_13_custom_openai_base_url_for_local_llm(self):
        mock_chat = self._mock_chat("Local Ollama banking answer.")
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "ollama-local",
                "OPENAI_MODEL": "llama3.1",
                "OPENAI_BASE_URL": "http://localhost:11434/v1",
            },
        ), patch.object(llm, "ChatOpenAI", return_value=mock_chat) as chat_cls:
            answer, mode = llm.explain_with_openai("English", "Explain CDB", [], {}, "Fallback")
        self.assertEqual((answer, mode), ("Local Ollama banking answer.", "openai"))
        self.assertEqual(chat_cls.call_args.kwargs["base_url"], "http://localhost:11434/v1")
        self.assertNotIn("store", chat_cls.call_args.kwargs)

    def test_14_missing_key_deterministic_fallback(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}), patch.object(llm, "ChatOpenAI") as chat_cls:
            answer, mode = llm.explain_with_openai("English", "Explain", [], {}, "Local answer")
        self.assertEqual((answer, mode), ("Local answer", "fallback"))
        chat_cls.assert_not_called()

    def test_15_provider_failure_deterministic_fallback(self):
        failing = MagicMock()
        failing.invoke.side_effect = RuntimeError("provider unavailable")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}), patch.object(
            llm, "ChatOpenAI", return_value=failing
        ):
            answer, mode = llm.explain_with_openai("English", "Explain", [], {}, "Local answer")
        self.assertEqual((answer, mode), ("Local answer", "fallback"))


class CareFirstUpsellAndLGPDTests(unittest.TestCase):
    """Care-first upsell gating and LGPD marketing_opt_in fail-closed enforcement."""

    def setUp(self):
        self.client = TestClient(main.app)
        self._env = patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "",
                "USE_OPENAI": "false",
                "LANGSMITH_API_KEY": "",
                "LANGFUSE_PUBLIC_KEY": "",
                "LANGFUSE_SECRET_KEY": "",
            },
        )
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_16_upsell_held_on_greeting_and_simulation(self):
        r1 = self.client.post(
            "/api/chat",
            json={"message": "Ola", "customer_id": "bank-ana", "language": "pt-BR"},
        ).json()
        self.assertFalse(r1["upsell"]["show"])
        self.assertEqual(r1["upsell"]["reason"], "awaiting_resolution")

        r2 = self.client.post(
            "/api/chat",
            json={
                "message": "Quanto rende este CDB?",
                "customer_id": "bank-ana",
                "thread_id": r1["thread_id"],
                "language": "pt-BR",
            },
        ).json()
        self.assertEqual(r2["intent"], "simulate")
        self.assertFalse(r2["upsell"]["show"])
        self.assertEqual(r2["upsell"]["reason"], "awaiting_resolution")

    def test_17_upsell_unlocked_after_resolution_with_opt_in(self):
        res = self.client.post(
            "/api/chat",
            json={
                "message": "Obrigado, ficou tudo claro!",
                "customer_id": "bank-ana",
                "language": "pt-BR",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["upsell"]["show"])
        self.assertTrue(data["upsell"]["eligible"])
        self.assertEqual(data["upsell"]["reason"], "post_resolution_usage_match")
        self.assertIn("LCI", data["upsell"]["message"])

    def test_18_upsell_paused_on_support_handoff(self):
        res = self.client.post(
            "/api/chat",
            json={
                "message": "Suspeita de fraude, preciso de suporte humano",
                "customer_id": "bank-ana",
                "language": "pt-BR",
            },
        ).json()
        self.assertTrue(res["handoff"])
        self.assertTrue(res["upsell"]["show"])
        self.assertFalse(res["upsell"]["eligible"])
        self.assertEqual(res["upsell"]["reason"], "handoff_priority")

    def test_19_lgpd_blocks_upsell_when_opt_in_false(self):
        with patch.object(graph, "cached_offer", side_effect=AssertionError("consent bypass")):
            res = self.client.post(
                "/api/chat",
                json={
                    "message": "Tem alguma oferta para meu perfil?",
                    "customer_id": "bank-carla",
                    "language": "pt-BR",
                },
            ).json()
        self.assertEqual(res["intent"], "offer")
        self.assertTrue(res["upsell"]["show"])
        self.assertFalse(res["upsell"]["eligible"])
        self.assertEqual(res["upsell"]["reason"], "lgpd_no_consent")

    def test_20_malformed_consent_fails_closed(self):
        for bad_consent in (None, "true", "false", 1):
            customer = deepcopy(products.DEMO_CUSTOMERS[0])
            customer["marketing_opt_in"] = bad_consent  # type: ignore[typeddict-item]
            with self.subTest(consent=bad_consent):
                res = graph.respond(
                    graph.DemoMessage(message="Tem alguma oferta?", language="pt-BR"),
                    customer=customer,
                )
                self.assertIsNone(res["upsell_offer"])
                self.assertIn("LGPD", res["reply"])


class LangSmithObservabilityAndUITests(unittest.TestCase):
    """LGPD PII masking, LangSmith tags/metadata/flush, and FastAPI UI endpoints."""

    def setUp(self):
        self.client = TestClient(main.app)
        self._env = patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "",
                "USE_OPENAI": "false",
                "LANGSMITH_API_KEY": "",
                "LANGFUSE_PUBLIC_KEY": "",
                "LANGFUSE_SECRET_KEY": "",
            },
        )
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_21_lgpd_pii_anonymizer_masks_cpf_email_phone(self):
        raw = {
            "message": "Meu CPF e 123.456.789-00, email ana.silva@banco.com.br e tel +55 (11) 98765-4321."
        }
        masked = graph.pii_anonymizer(raw)
        text = masked["message"]
        self.assertIn("<CPF>", text)
        self.assertIn("<EMAIL>", text)
        self.assertIn("<PHONE>", text)
        self.assertNotIn("123.456.789-00", text)
        self.assertNotIn("ana.silva@banco.com.br", text)
        self.assertNotIn("98765-4321", text)

    def test_22_langsmith_tags_metadata_and_sync_flush(self):
        fake_tracer = MagicMock()
        fake_client = MagicMock()
        with patch.object(graph, "_get_secure_tracer", return_value=(fake_tracer, fake_client)), \
                patch.object(graph, "wait_for_all_tracers") as wait_fn, \
                patch.object(graph.graph, "invoke", wraps=graph.graph.invoke) as invoke_spy:
            graph.respond(graph.DemoMessage(message="Quanto rende?", language="pt-BR"))
        config = invoke_spy.call_args.kwargs["config"]
        self.assertIn("bank-support", config["tags"])
        self.assertIn("lgpd:masked", config["tags"])
        self.assertIn("lang:pt", config["tags"])
        self.assertEqual(config["metadata"]["prompt_version"], graph.PROMPT_VERSION)
        self.assertEqual(config["metadata"]["router_mode"], "hybrid-deterministic")
        self.assertIn("customer_tier", config["metadata"])
        self.assertIn("opt_in_marketing", config["metadata"])
        wait_fn.assert_called_once()
        fake_client.flush.assert_called_once()

    def test_23_observability_endpoint_non_secret_contract(self):
        res = self.client.get("/api/observability")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["openai_configured"])
        self.assertFalse(data["langsmith_configured"])
        self.assertEqual(data["langsmith_status"], "not_configured")
        self.assertFalse(data["langfuse_configured"])
        self.assertEqual(data["langfuse_status"], "not_configured")
        self.assertTrue(data["lgpd_pii_masking"])
        self.assertEqual(data["masked_entities"], ["<CPF>", "<EMAIL>", "<PHONE>"])

    def test_24_ui_homepage_health_products_and_customers(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("LangGraph Workflow", home.text)

        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        self.assertEqual(len(self.client.get("/products").json()), 3)
        cust = self.client.get("/api/customers").json()
        self.assertEqual(len(cust["customers"]), 3)
        self.assertEqual(len(cust["products"]), 3)

    def test_25_webhook_demo_contract_and_http_422(self):
        ok = self.client.post("/webhook/demo", json={"message": "Quanto rende?"})
        self.assertEqual(ok.status_code, 200)
        body = ok.json()
        self.assertTrue(body["demo"])
        self.assertEqual(body["intent"], "simulate")
        self.assertTrue(body["thread_id"])
        self.assertIsNotNone(body["simulation"])

        bad = self.client.post("/webhook/demo", json={"message": "   "})
        self.assertEqual(bad.status_code, 422)

    def test_26_langfuse_handler_attached_with_session_and_flush(self):
        fake_lf_handler = MagicMock()
        fake_lf_client = MagicMock()
        with patch.object(
            graph, "_get_secure_langfuse_handler", return_value=(fake_lf_handler, fake_lf_client)
        ), patch.object(graph.graph, "invoke", wraps=graph.graph.invoke) as invoke_spy:
            res = graph.respond(graph.DemoMessage(message="Quanto rende?", language="pt-BR"))
        config = invoke_spy.call_args.kwargs["config"]
        self.assertIn(fake_lf_handler, config["callbacks"])
        self.assertEqual(config["metadata"]["langfuse_session_id"], res["thread_id"])
        self.assertIn("lgpd:masked", config["metadata"]["langfuse_tags"])
        fake_lf_client.flush.assert_called_once()

    def test_27_langfuse_mask_function_strips_pii(self):
        masked = graph.mask_pii_for_langfuse(
            data={"input": "CPF 123.456.789-00, email user@bank.com, tel (11) 99999-8888"}
        )
        self.assertIn("<CPF>", masked["input"])
        self.assertIn("<EMAIL>", masked["input"])
        self.assertIn("<PHONE>", masked["input"])
        self.assertNotIn("123.456.789-00", masked["input"])


class DocumentExtractionAndEvalTests(unittest.TestCase):
    """Structured contract extraction, Schema Validation, Grounding Guard, and CUAD-style evals."""

    def setUp(self):
        self.client = TestClient(main.app)
        self._env = patch.dict(os.environ, {"OPENAI_API_KEY": "", "USE_OPENAI": "false"})
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_28_extract_messy_contract_normalizes_dates_units_and_simulates(self):
        res = self.client.post(
            "/api/extract",
            json={
                "text": (
                    "CERTIFICADO LCI — Emissor: Credito Sul\n"
                    "Vigencia: 15/06/2027 com prazo de 6 meses.\n"
                    "Taxa: 10,5% a.a., aplicacao minima de mil reais, isento de IR.\n"
                    "Rescisao antecipada vedada antes do vencimento."
                ),
                "mode": "text_llm",
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        ext = body["extracted"]
        self.assertTrue(body["schema_valid"])
        self.assertEqual(body["hallucination_flags"], [])
        self.assertEqual(ext["document_type"], "LCI")
        self.assertEqual(ext["effective_date"], "2027-06-15")
        self.assertEqual(ext["term_days"], 180)
        self.assertEqual(ext["annual_rate_pct"], 10.5)
        self.assertEqual(ext["minimum_amount_brl"], 1000.0)
        self.assertTrue(ext["tax_exempt"])
        self.assertIsNotNone(body["simulation_preview"])

    def test_29_grounding_guard_catches_hallucinated_rate_and_invalid_date(self):
        import extractor

        raw = extractor.RawContractExtraction(
            counterparty_or_issuer="Banco Inventado",
            document_type="CDB",
            effective_date="not-a-date",
            term_days=180,
            annual_rate_pct=19.9,
            minimum_amount_brl=500.0,
        )
        cleaned, _, errors, flags, score = extractor.validate_and_ground(
            raw, "CDB Banco Real — Prazo: 180 dias, taxa 11% a.a., minimo R$ 500,00."
        )
        self.assertTrue(errors)
        self.assertIsNone(cleaned.effective_date)
        flagged_fields = {f.field for f in flags}
        self.assertIn("annual_rate_pct", flagged_fields)
        self.assertIn("counterparty_or_issuer", flagged_fields)
        self.assertLess(score, 1.0)

    def test_30_extract_samples_and_cuad_eval_endpoints(self):
        samples = self.client.get("/api/extract/samples")
        self.assertEqual(samples.status_code, 200)
        self.assertGreaterEqual(len(samples.json()["samples"]), 4)

        ev = self.client.get("/api/eval")
        self.assertEqual(ev.status_code, 200)
        data = ev.json()
        self.assertTrue(data["available"])
        self.assertEqual(data["report"]["documents_count"], 12)
        self.assertIn("per_field", data["report"])
        self.assertIn("termination_clause", data["report"]["per_field"])

    def test_31_greeting_fast_path_skips_llm_call(self):
        with patch.object(llm, "explain_with_openai") as provider:
            res = graph.respond(graph.DemoMessage(message="Hello", language="en"), use_llm=True)
            done = graph.respond(graph.DemoMessage(message="Thanks, all good!", language="en"), use_llm=True)
        self.assertEqual(res["intent"], "greeting")
        self.assertIn("Ana Silva", res["reply"])
        self.assertIn("How can I help you today", res["reply"])
        self.assertIn("simulate it for you", done["reply"])
        provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
