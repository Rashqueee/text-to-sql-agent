"""Small local checks for the cache and numbered experiment scripts."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from langchain_core.language_models.fake_chat_models import FakeListChatModel

import schema
from config import SCENARIOS
from agents.multi_agent.graph import run_multi_agent
from agents.single_agent.graph import run_single_agent


def script(number: str):
    path = next((PROJECT_ROOT / "scripts").glob(f"{number}_*.py"))
    spec = importlib.util.spec_from_file_location(f"script_{number}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SchemaCacheTests(unittest.TestCase):
    def test_catalog_preserves_quoted_postgres_column_names(self):
        class Cursor:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return None

            def execute(self, *_):
                return None

            def fetchall(self):
                return [("laboratory", "Examination Date", "date"),
                        ("laboratory", "Patient ID", "bigint")]

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return None

            def cursor(self):
                return Cursor()

        group = {"db_id": "demo", "table_names_original": ["Laboratory"],
                 "column_names_original": [[-1, "*"], [0, "Examination Date"],
                                           [0, "Patient ID"]],
                 "primary_keys": [[1, 2]], "foreign_keys": []}
        with patch.object(schema, "_metadata", return_value={"demo": group}), \
             patch.object(schema, "_descriptions", return_value={}), \
             patch.object(schema, "read_only_connection", return_value=Connection()):
            catalog = schema.search_schema("demo")
        columns = catalog["tables"][0]["columns"]
        self.assertEqual([column["name"] for column in columns],
                         ["Examination Date", "Patient ID"])
        self.assertTrue(all(column["primary_key"] for column in columns))

    def test_all_metadata_groups_are_cached_and_read(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(schema, "SCHEMA_CACHE_ROOT", Path(directory)), \
                 patch.object(schema, "search_schema", side_effect=lambda db_id: {
                     "status": "success", "db_id": db_id, "tables": [], "relationships": []}) as build:
                self.assertEqual(schema.prepare_schema_cache(), 11)
                self.assertEqual(build.call_count, 11)
                for db_id in schema._metadata():
                    self.assertEqual(schema.read_cached_schema(db_id)["db_id"], db_id)


class ScriptTests(unittest.TestCase):
    def test_run_passes_only_question_fields_to_graph(self):
        run = script("03")
        case = {"question_id": 1, "db_id": "db", "question": "Count", "evidence": "",
                "difficulty": "simple", "SQL": "GOLD SQL"}
        result = {"question_id": 1, "db_id": "db", "final_sql": "SELECT 1",
                  "candidate_history": [], "stop_reason": "execution_passed", "model_calls": 1,
                  "usage_trace": [{"input_tokens": None, "output_tokens": 3,
                                   "total_tokens": None}], "tool_trace": [{"tool": "execute_tool"}],
                  "selected_schema": {}}
        with patch.object(run, "read_cached_schema", return_value={"status": "success", "db_id": "db"}) as cache, \
             patch.object(run, "run_single_agent", return_value=result) as graph, \
             patch.object(run.time, "perf_counter", side_effect=[10.0, 10.2]):
            record = run.run_case(case, "A", object(), object())
        self.assertEqual(cache.call_count, 1)
        self.assertEqual(set(graph.call_args.args[0]), {"question_id", "db_id", "question", "evidence"})
        self.assertNotIn("selected_schema", record)
        self.assertIsNone(record["total_tokens"])
        self.assertEqual(record["tool_trace"], [{"tool": "execute_tool"}])
        self.assertEqual(record["latency_seconds"], 0.2)

    def test_cache_failure_is_saved_as_technical_record(self):
        run = script("03")
        case = {"question_id": 1, "db_id": "db", "question": "Count", "evidence": "",
                "difficulty": "simple", "SQL": "GOLD SQL"}
        with patch.object(run, "read_cached_schema", side_effect=FileNotFoundError("cache missing")), \
             patch.object(run, "run_single_agent") as graph:
            record = run.run_case(case, "A", object(), object())
        graph.assert_not_called()
        self.assertEqual(record["stop_reason"], "schema_error")
        self.assertIsNone(record["final_sql"])
        self.assertEqual(record["tool_trace"], [])
        self.assertIsNone(record["latency_seconds"])
        with patch.object(run, "read_cached_schema", side_effect=FileNotFoundError("cache missing")):
            multi_record = run.run_case(case, "B", object(), object())
        self.assertEqual((multi_record["sub_questions"], multi_record["sub_sqls"]), ([], []))

    def test_all_twelve_scenarios_use_the_cached_catalog_and_evidence_mode(self):
        run = script("03")
        case = {"question_id": 1, "db_id": "db", "question": "Return one", "evidence": "official hint",
                "difficulty": "simple", "SQL": "GOLD SQL"}
        catalog = {"status": "success", "db_id": "db", "tables": [], "relationships": []}
        selector = '{"schema_focus":{"tables":[],"columns":{}},"schema_rationale":"none"}'
        decomposer = '{"sub_questions":["Return one"],"sub_sqls":["SELECT 1"]}'
        with patch.object(run, "read_cached_schema", return_value=catalog) as cache, \
             patch("agents.common.nodes.execute_tool") as execute:
            execute.invoke.return_value = {"status": "success", "preview_rows": [{"one": 1}]}
            for scenario, (architecture, model_id, include_evidence) in SCENARIOS.items():
                single_scenario = architecture == "single"
                model = FakeListChatModel(responses=["SELECT 1"] if single_scenario else
                                          [selector, decomposer])
                graph = (run.build_single_agent_graph(model) if single_scenario else
                         run.build_multi_agent_graph(model))
                record = run.run_case(case, scenario, model, graph)
                self.assertEqual(record["stop_reason"], "execution_passed")
                self.assertEqual(record["tool_trace"][0]["tool"], "execute_tool")
                self.assertEqual(record["final_sql"], "SELECT 1")
                self.assertEqual(record["evidence_mode"],
                                 "with_evidence" if include_evidence else "without_evidence")
                self.assertEqual(record["model_id"], model_id)
                self.assertEqual(record["model_calls"], 1 if single_scenario else 2)
                if architecture == "multi":
                    self.assertEqual((record["sub_questions"], record["sub_sqls"]),
                                     (["Return one"], ["SELECT 1"]))
                else:
                    self.assertNotIn("sub_questions", record)
                self.assertNotIn("SQL", record)
        self.assertEqual(cache.call_count, 12)

    def test_without_evidence_scenario_passes_empty_evidence_to_graph(self):
        run = script("03")
        case = {"question_id": 1, "db_id": "db", "question": "Return one",
                "evidence": "official hint", "difficulty": "simple", "SQL": "GOLD SQL"}
        result = {"question_id": 1, "db_id": "db", "final_sql": "SELECT 1",
                  "candidate_history": [], "stop_reason": "execution_passed", "model_calls": 1,
                  "usage_trace": [{"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}],
                  "tool_trace": [], "selected_schema": {}}
        with patch.object(run, "read_cached_schema", return_value={"status": "success"}), \
             patch.object(run, "run_single_agent", return_value=result) as graph:
            run.run_case(case, "G", object(), object())
        self.assertEqual(graph.call_args.args[0]["evidence"], "")

    def test_resume_skips_existing_question_files(self):
        run = script("03")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data"
            source.mkdir()
            (source / "mini_dev_postgresql.json").write_text(json.dumps([
                {"question_id": 1, "db_id": "db", "question": "Count", "evidence": "",
                 "difficulty": "simple", "SQL": "GOLD SQL"}]), encoding="utf-8")
            result = {"stop_reason": "execution_passed"}
            with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"}), \
                 patch.object(run, "DATA_ROOT", source), patch.object(run, "RESULTS_ROOT", root / "results"), \
                 patch.object(run, "warmup_model") as warmup, \
                 patch.object(run, "create_model", return_value=object()), \
                 patch.object(run, "build_single_agent_graph", return_value=object()), \
                 patch.object(run, "build_multi_agent_graph", return_value=object()), \
                 patch.object(run, "run_case", return_value=result) as run_case:
                first = run.main()
                self.assertEqual(run_case.call_count, 12)
                self.assertEqual(warmup.call_count, 6)
                self.assertEqual(run.main(), first)
                self.assertEqual(run_case.call_count, 12)
                self.assertEqual(warmup.call_count, 6)
                self.assertNotEqual(run.main(new_run=True), first)
                self.assertEqual(run_case.call_count, 24)
                self.assertEqual(warmup.call_count, 12)

    def test_evaluator_uses_json_gold_and_ignores_row_order(self):
        evaluate = script("04")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data"
            source.mkdir()
            (source / "mini_dev_postgresql.json").write_text(json.dumps([
                {"question_id": 1, "db_id": "db", "SQL": "SELECT gold"}]), encoding="utf-8")
            results = root / "results"
            (results / "latest_run.json").parent.mkdir()
            (results / "latest_run.json").write_text('{"run_id":"test"}', encoding="utf-8")
            (results / "test").mkdir(parents=True, exist_ok=True)
            for scenario in SCENARIOS:
                path = results / "test" / "records" / scenario / "1.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{"final_sql":"SELECT predicted"}', encoding="utf-8")
            all_rows = [(1,), (2,)]
            with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"}), \
                 patch.object(evaluate, "DATA_ROOT", source), patch.object(evaluate, "RESULTS_ROOT", results), \
                 patch.object(evaluate, "execute_rows", side_effect=[all_rows, *([all_rows] * len(SCENARIOS))]) as execute, \
                 patch.object(evaluate, "rves_score", return_value=(1.0, 0.01, 0.01)):
                (results / "test" / "manifest.json").write_text(
                    json.dumps(evaluate.experiment_manifest()), encoding="utf-8")
                self.assertEqual(evaluate.main(), 12)
            self.assertEqual(execute.call_args_list[0].args, ("SELECT gold",))
            self.assertEqual(json.loads((results / "test" / "evaluations" / "A" / "1.json").read_text())["ex"], 1)

    def test_official_bird_soft_f1_preserves_row_order_and_ignores_column_order(self):
        evaluate = script("04")
        gold = [("apple", 325), ("banana", 119)]
        pred = [(325, "apple"), (119, "banana")]
        self.assertEqual(evaluate.soft_f1(pred, gold), 1.0)
        self.assertEqual(evaluate.soft_f1(list(reversed(pred)), gold), 0.0)
        self.assertEqual(evaluate.soft_f1([], []), 1.0)
        self.assertEqual(evaluate.soft_f1([], gold), 0.0)
        self.assertEqual(evaluate.soft_f1([gold[0]], gold), 2 / 3)

    def test_exact_match_compares_postgres_ast_without_position_metadata(self):
        evaluate = script("04")
        self.assertEqual(evaluate.exact_match("SELECT a FROM t", "SELECT a\nFROM t"), 1)
        self.assertEqual(evaluate.exact_match("SELECT 1", "SELECT 2"), 0)
        self.assertEqual(evaluate.exact_match("not sql", "SELECT 1"), 0)
        self.assertEqual(evaluate.exact_match(None, "SELECT 1"), 0)

    def test_analysis_generates_paired_outputs(self):
        analyze = script("05")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data"
            source.mkdir()
            (source / "mini_dev_postgresql.json").write_text(json.dumps([
                {"question_id": 1, "db_id": "db", "difficulty": "simple",
                 "evidence": "official hint"}]), encoding="utf-8")
            results = root / "results"
            results.mkdir()
            (results / "latest_run.json").write_text('{"run_id":"test"}', encoding="utf-8")
            (results / "test" / "manifest.json").parent.mkdir(parents=True, exist_ok=True)
            evaluation_fields = {"exact_match": 1, "ex": 1, "soft_f1": 1.0, "r_ves": 1.0,
                                 "valid_sql": 1, "status": "evaluated"}
            for scenario in SCENARIOS:
                record_path = results / "test" / "records" / scenario / "1.json"
                evaluation_path = results / "test" / "evaluations" / scenario / "1.json"
                record_path.parent.mkdir(parents=True, exist_ok=True)
                evaluation_path.parent.mkdir(parents=True, exist_ok=True)
                record_path.write_text(json.dumps({"scenario": scenario, "question_id": 1,
                    "db_id": "db", "difficulty": "simple",
                    "latency_seconds": None if scenario == "A" else 2 if scenario in "BD" else 1,
                    "total_tokens": 20 if scenario in "BD" else 10, "model_calls": 1,
                    "stop_reason": "execution_passed"}), encoding="utf-8")
                evaluation_path.write_text(json.dumps(evaluation_fields), encoding="utf-8")
            with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"}), \
                 patch.object(analyze, "DATA_ROOT", source), patch.object(analyze, "RESULTS_ROOT", results):
                (results / "test" / "manifest.json").write_text(
                    json.dumps(analyze.experiment_manifest()), encoding="utf-8")
                output = analyze.main()
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("A-B", summary["pairs"])
            self.assertEqual(summary["pairs"]["A-B"]["latency_seconds"]["known"], 0)
            self.assertEqual(len((output / "pairs.csv").read_text(encoding="utf-8").splitlines()), 25)

    def test_create_model_and_manifest_enforce_16k_num_ctx(self):
        from config import (
            MODEL_MAX_OUTPUT_TOKENS,
            MODEL_NUM_CTX,
            MODEL_TEMPERATURE,
            experiment_manifest,
        )
        from llm import create_model

        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"}):
            self.assertEqual(MODEL_NUM_CTX, 16_384)
            self.assertEqual(experiment_manifest()["model_num_ctx"], 16_384)
            model = create_model("qwen2.5-coder:7b")
        self.assertEqual(model.num_ctx, 16_384)
        self.assertEqual(model.num_predict, MODEL_MAX_OUTPUT_TOKENS)
        self.assertEqual(model.temperature, MODEL_TEMPERATURE)
        self.assertEqual(model.keep_alive, "30m")
        self.assertEqual(model.client_kwargs["headers"]["ngrok-skip-browser-warning"], "true")

    def test_runner_supports_partial_scenarios_limit_and_status(self):
        run = script("03")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data"
            source.mkdir()
            (source / "mini_dev_postgresql.json").write_text(json.dumps([
                {"question_id": qid, "db_id": "db", "question": f"Q{qid}", "evidence": "",
                 "difficulty": "simple", "SQL": "GOLD SQL"}
                for qid in (1, 2, 3)
            ]), encoding="utf-8")
            results_root = root / "results"
            result = {"stop_reason": "execution_passed", "latency_seconds": 1.2}
            with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"}), \
                 patch.object(run, "DATA_ROOT", source), patch.object(run, "RESULTS_ROOT", results_root), \
                 patch.object(run, "warmup_model") as warmup, \
                 patch.object(run, "create_model", return_value=object()), \
                 patch.object(run, "build_single_agent_graph", return_value=object()), \
                 patch.object(run, "build_multi_agent_graph", return_value=object()), \
                 patch.object(run, "run_case", return_value=result) as run_case:
                run.main(new_run=True, scenarios=["A", "B"], limit=4)
                self.assertEqual(run_case.call_count, 4)
                self.assertEqual(warmup.call_count, 1)
                self.assertEqual(len(list((results_root).glob("*/records/A/*.json"))), 3)
                self.assertEqual(len(list((results_root).glob("*/records/B/*.json"))), 1)
                self.assertEqual(len(list((results_root).glob("*/records/C/*.json"))), 0)

                run.main(scenarios=["a", "b"])
                self.assertEqual(run_case.call_count, 6)
                self.assertEqual(len(list((results_root).glob("*/records/B/*.json"))), 3)
                self.assertEqual(len(list((results_root).glob("*/records/C/*.json"))), 0)

                with self.assertRaises(ValueError):
                    run.main(scenarios=["Z"])
                with self.assertRaises(ValueError):
                    run.main(limit=0)

            env_without_ollama = {k: v for k, v in os.environ.items() if k != "OLLAMA_BASE_URL"}
            with patch.dict(os.environ, env_without_ollama, clear=True), \
                 patch.object(run, "DATA_ROOT", source), patch.object(run, "RESULTS_ROOT", results_root):
                status = run.print_status()
            self.assertEqual(status["records"], 6)
            self.assertEqual(status["scenarios"]["A"]["records"], 3)
            self.assertEqual(status["scenarios"]["B"]["records"], 3)
            self.assertEqual(status["scenarios"]["C"]["records"], 0)

    def test_evaluator_supports_incremental_and_scenario_filtered_evaluation(self):
        evaluate = script("04")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data"
            source.mkdir()
            (source / "mini_dev_postgresql.json").write_text(json.dumps([
                {"question_id": 1, "db_id": "db", "SQL": "SELECT gold"}]), encoding="utf-8")
            results = root / "results"
            results.mkdir()
            (results / "latest_run.json").write_text('{"run_id":"test"}', encoding="utf-8")
            (results / "test").mkdir(parents=True, exist_ok=True)
            for scenario in ("A", "B"):
                path = results / "test" / "records" / scenario / "1.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{"final_sql":"SELECT predicted"}', encoding="utf-8")
            all_rows = [(1,)]
            with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"}), \
                 patch.object(evaluate, "DATA_ROOT", source), patch.object(evaluate, "RESULTS_ROOT", results), \
                 patch.object(evaluate, "execute_rows", side_effect=[all_rows, all_rows, all_rows, all_rows]), \
                 patch.object(evaluate, "rves_score", return_value=(1.0, 0.01, 0.01)):
                (results / "test" / "manifest.json").write_text(
                    json.dumps(evaluate.experiment_manifest()), encoding="utf-8")
                self.assertEqual(evaluate.main(scenarios=["A"]), 1)
                self.assertTrue((results / "test" / "evaluations" / "A" / "1.json").is_file())
                self.assertFalse((results / "test" / "evaluations" / "B" / "1.json").is_file())
                self.assertEqual(evaluate.main(), 1)
                self.assertTrue((results / "test" / "evaluations" / "B" / "1.json").is_file())


class GraphTests(unittest.TestCase):
    case = {"question_id": 1, "db_id": "db", "question": "Return one", "evidence": ""}
    catalog = {"status": "success", "db_id": "db", "tables": [
        {"name": "items", "columns": [{"name": "id"}]}], "relationships": []}

    def test_both_graphs_run_with_scripted_models(self):
        selector = '{"schema_focus":{"tables":["unknown"],"columns":{"unknown":["made_up"]}},"schema_rationale":"choice"}'
        decomposer = '{"sub_questions":["Return one"],"sub_sqls":["SELECT 1"]}'
        with patch("agents.common.nodes.execute_tool") as execute:
            execute.invoke.return_value = {"status": "success", "preview_rows": [{"one": 1}]}
            single = run_single_agent(self.case, model=FakeListChatModel(responses=["SELECT 1"]),
                                      schema_catalog=self.catalog)
            multi = run_multi_agent(self.case, model=FakeListChatModel(responses=[selector, decomposer]),
                                    schema_catalog=self.catalog)
        self.assertEqual((single["stop_reason"], single["model_calls"]), ("execution_passed", 1))
        self.assertEqual((multi["stop_reason"], multi["model_calls"]), ("execution_passed", 2))
        self.assertEqual(multi["schema_focus"]["tables"], ["unknown"])
        self.assertEqual(multi["sub_questions"], ["Return one"])
        self.assertEqual(multi["sub_sqls"], ["SELECT 1"])
        self.assertNotIn("decomposition_steps", multi)
        self.assertNotIn("initial_sql", multi)
        self.assertEqual((multi["candidate_count"], multi["retry_count"]), (1, 0))

    def test_decomposer_keeps_intermediate_sql_out_of_execution(self):
        selector = '{"schema_focus":{"tables":["items"],"columns":{"items":["id"]}},"schema_rationale":"choice"}'
        decomposer = json.dumps({"sub_questions": ["Find item IDs", "Count the items"],
                                 "sub_sqls": ["SELECT id FROM items", "SELECT COUNT(*) FROM items"]})
        with patch("agents.common.nodes.execute_tool") as execute:
            execute.invoke.return_value = {"status": "success", "preview_rows": [{"count": 1}]}
            multi = run_multi_agent(self.case, model=FakeListChatModel(responses=[selector, decomposer]),
                                    schema_catalog=self.catalog)
        self.assertEqual(multi["stop_reason"], "execution_passed")
        self.assertEqual(multi["sub_questions"], ["Find item IDs", "Count the items"])
        self.assertEqual(multi["sub_sqls"], ["SELECT id FROM items", "SELECT COUNT(*) FROM items"])
        self.assertEqual(multi["candidate_history"][0]["sql"], "SELECT COUNT(*) FROM items")
        self.assertEqual((multi["candidate_count"], multi["retry_count"], multi["model_calls"]), (1, 0, 2))
        execute.invoke.assert_called_once_with({"sql": "SELECT COUNT(*) FROM items", "db_id": "db"})

    def test_decomposer_rejects_invalid_pair_lists_before_execution(self):
        selector = '{"schema_focus":{"tables":[],"columns":{}},"schema_rationale":"none"}'
        invalid = [
            '{"sub_questions":["Return one"]}',
            '{"sub_questions":[],"sub_sqls":[]}',
            '{"sub_questions":["One"],"sub_sqls":["SELECT 1","SELECT 2"]}',
            '{"sub_questions":"One","sub_sqls":["SELECT 1"]}',
            '{"sub_questions":[1],"sub_sqls":["SELECT 1"]}',
            '{"sub_questions":["One"],"sub_sqls":["  "]}',
            json.dumps({"sub_questions": ["One"] * 6, "sub_sqls": ["SELECT 1"] * 6}),
            'not json',
        ]
        with patch("agents.common.nodes.execute_tool") as execute:
            for response in invalid:
                with self.subTest(response=response):
                    multi = run_multi_agent(self.case,
                                            model=FakeListChatModel(responses=[selector, response]),
                                            schema_catalog=self.catalog)
                    self.assertEqual(multi["stop_reason"], "invalid_model_output")
                    self.assertEqual((multi["candidate_count"], multi["model_calls"]), (0, 2))
                    self.assertEqual((multi["sub_questions"], multi["sub_sqls"]), ([], []))
            execute.invoke.assert_not_called()

    def test_fenced_decomposition_and_three_refinements(self):
        from agents.common.nodes import invoke_model as real_invoke_model

        selector = '{"schema_focus":{"tables":[],"columns":{}},"schema_rationale":"none"}'
        decomposition = '```json\n' + json.dumps({
            "sub_questions": ["Find an item", "Return one"],
            "sub_sqls": ["SELECT id FROM items", "SELECT bad FROM items"]}) + '\n```'
        contexts = []

        def capture(model, state, phase, system, context):
            if phase == "refiner":
                contexts.append(context)
            return real_invoke_model(model, state, phase, system, context)

        with patch("agents.common.nodes.execute_tool") as execute, \
             patch("agents.multi_agent.nodes.invoke_model", side_effect=capture):
            execute.invoke.return_value = {"status": "sql_error", "error_code": "42703",
                                           "error_message": "missing column"}
            multi = run_multi_agent(self.case, model=FakeListChatModel(responses=[
                selector, decomposition, "SELECT 1", "SELECT 2", "SELECT 3"]),
                schema_catalog=self.catalog)
        self.assertEqual((multi["candidate_count"], multi["retry_count"], multi["model_calls"]), (4, 3, 5))
        self.assertEqual(multi["stop_reason"], "retry_limit")
        self.assertEqual(multi["final_sql"], "SELECT 3")
        self.assertEqual(execute.invoke.call_count, 4)
        self.assertTrue(all(isinstance(item, list) for item in contexts))
        self.assertTrue(all('Sub-questions: ["Find an item", "Return one"]' in item[0].content for item in contexts))
        self.assertTrue(all('Sub-SQLs: ["SELECT id FROM items", "SELECT bad FROM items"]' in item[0].content for item in contexts))
        self.assertEqual(len(contexts[-1]), 7)

    def test_query_canceled_timeout_is_classified_as_timeout_and_prediction_error(self):
        from contextlib import contextmanager
        from unittest.mock import MagicMock
        import psycopg2
        from agents.common import nodes as common_nodes

        evaluate = script("04")
        fake_cursor = MagicMock()
        fake_cursor.__enter__.return_value = fake_cursor
        fake_cursor.execute.side_effect = psycopg2.errors.QueryCanceled("canceling statement due to statement timeout")
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor

        @contextmanager
        def fake_ro_connection():
            yield fake_conn

        with patch.object(common_nodes, "read_only_connection", fake_ro_connection), \
             patch.object(common_nodes, "set_statement_timeout"):
            tool_result = common_nodes.execute_tool.invoke({"sql": "SELECT 1", "db_id": "db"})
        self.assertEqual(tool_result["status"], "timeout")
        self.assertEqual(tool_result["error_code"], "57014")

        with patch.object(evaluate, "execute_rows",
                          side_effect=psycopg2.errors.QueryCanceled("canceling statement due to statement timeout")):
            outcome = evaluate.evaluate_case("SELECT 1", "SELECT 1", [(1,)])
        self.assertEqual(outcome["status"], "prediction_error")
        self.assertEqual((outcome["ex"], outcome["valid_sql"], outcome["soft_f1"], outcome["r_ves"]),
                         (0, 0, 0.0, 0.0))

    def test_runner_fail_fast_aborts_on_consecutive_infra_errors_and_preserves_isolated_errors(self):
        run = script("03")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data"
            source.mkdir()
            cases = [
                {"question_id": i, "db_id": "db", "question": "Q", "evidence": "", "difficulty": "simple", "SQL": "SELECT 1"}
                for i in (1, 2, 3)
            ]
            (source / "mini_dev_postgresql.json").write_text(json.dumps(cases), encoding="utf-8")

            results = root / "results"
            with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"}), \
                 patch.object(run, "DATA_ROOT", source), patch.object(run, "RESULTS_ROOT", results), \
                 patch.object(run, "SCENARIOS", {"A": ("single", "qwen2.5-coder:7b", True)}), \
                 patch.object(run, "warmup_model"), \
                 patch.object(run, "create_model", return_value=object()), \
                 patch.object(run, "build_single_agent_graph", return_value=object()), \
                 patch.object(run, "run_case", side_effect=[
                     {"stop_reason": "model_error", "failure_detail": "timeout 1"},
                     {"stop_reason": "model_error", "failure_detail": "timeout 2"},
                     {"stop_reason": "execution_passed"},
                 ]):
                run_dir = run.main()
            for qid in (1, 2, 3):
                self.assertTrue((run_dir / "records" / "A" / f"{qid}.json").is_file())

            with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"}), \
                 patch.object(run, "DATA_ROOT", source), patch.object(run, "RESULTS_ROOT", results), \
                 patch.object(run, "SCENARIOS", {"A": ("single", "qwen2.5-coder:7b", True)}), \
                 patch.object(run, "warmup_model"), \
                 patch.object(run, "create_model", return_value=object()), \
                 patch.object(run, "build_single_agent_graph", return_value=object()), \
                 patch.object(run, "run_case", side_effect=[
                     {"stop_reason": "model_error", "failure_detail": "outage 1"},
                     {"stop_reason": "database_unavailable", "failure_detail": "outage 2"},
                     {"stop_reason": "model_error", "failure_detail": "outage 3"},
                 ]):
                with self.assertRaises(RuntimeError):
                    run.main(new_run=True)
            latest_id = json.loads((results / "latest_run.json").read_text(encoding="utf-8"))["run_id"]
            for qid in (1, 2, 3):
                self.assertFalse((results / latest_id / "records" / "A" / f"{qid}.json").exists())

    def test_sql_text_strips_markdown_sql_fences(self):
        from types import SimpleNamespace
        from agents.common.parsing import sql_text

        self.assertEqual(sql_text(SimpleNamespace(content="  SELECT 1;  ")), "SELECT 1;")
        self.assertEqual(
            sql_text(SimpleNamespace(content="```sql\nSELECT 1;\n```")),
            "SELECT 1;",
        )
        self.assertEqual(
            sql_text(SimpleNamespace(content="Here is the query:\n```postgresql\nSELECT 2;\n```\nHope this helps.")),
            "SELECT 2;",
        )

    def test_parse_json_object_handles_trailing_prose_and_raw_newlines(self):
        from agents.common.parsing import parse_json_object

        trailing = '{"sub_questions": ["Q"], "sub_sqls": ["SELECT 1"]}\nNote: filtered by id.'
        self.assertEqual(parse_json_object(trailing)["sub_sqls"], ["SELECT 1"])

        surrounded = 'Sure, here is the JSON:\n{"schema_focus": {"tables": ["t"], "columns": {}}, "schema_rationale": "r"}\nDone.'
        self.assertEqual(parse_json_object(surrounded)["schema_focus"]["tables"], ["t"])

        raw_newline = '{"sub_questions": ["Q"], "sub_sqls": ["SELECT *\nFROM bond\nLIMIT 1"]}'
        self.assertEqual(parse_json_object(raw_newline)["sub_sqls"], ["SELECT *\nFROM bond\nLIMIT 1"])

        with self.assertRaises(ValueError):
            parse_json_object("no json here")

    def test_warmup_model_sends_one_token_preload_request(self):
        from unittest.mock import MagicMock
        import llm

        fake_resp = MagicMock()
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.read.return_value = b"{}"

        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434/"}), \
             patch.object(llm.urllib.request, "urlopen", return_value=fake_resp) as mock_urlopen:
            llm.warmup_model("qwen2.5-coder:7b")

        req = mock_urlopen.call_args.args[0]
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(req.headers.get("Ngrok-skip-browser-warning"), "true")
        self.assertEqual(body["model"], "qwen2.5-coder:7b")
        self.assertEqual(body["messages"], [{"role": "user", "content": "Reply OK"}])
        self.assertIs(body["stream"], False)
        self.assertEqual(body["options"], {"num_ctx": 16_384, "temperature": 0, "num_predict": 1})
        self.assertEqual(body["keep_alive"], "30m")

    def test_format_schema_and_prune_schema_preserve_pks_fks_and_fallback(self):
        from agents.common.prompts import format_schema, prune_schema

        catalog = {
            "status": "success",
            "db_id": "card_games",
            "tables": [
                {
                    "name": "cards",
                    "metadata_name": "cards",
                    "columns": [
                        {"name": "id", "primary_key": True, "postgres_type": "bigint", "column_description": "pk", "value_description": "", "sample_values": ["1", "2"]},
                        {"name": "uuid", "primary_key": False, "postgres_type": "text", "column_description": "uuid", "value_description": "", "sample_values": ["u1"]},
                        {"name": "rarity", "primary_key": False, "postgres_type": "text", "column_description": "", "value_description": "", "sample_values": ["mythic", "rare"]},
                        {"name": "watermark", "primary_key": False, "postgres_type": "text", "column_description": "", "value_description": "", "sample_values": []},
                    ],
                },
                {
                    "name": "legalities",
                    "metadata_name": "legalities",
                    "columns": [
                        {"name": "id", "primary_key": True, "postgres_type": "bigint", "column_description": "", "value_description": "", "sample_values": []},
                        {"name": "uuid", "primary_key": False, "postgres_type": "text", "column_description": "", "value_description": "", "sample_values": ["u1"]},
                        {"name": "format", "primary_key": False, "postgres_type": "text", "column_description": "", "value_description": "", "sample_values": ["gladiator"]},
                    ],
                },
                {
                    "name": "sets",
                    "metadata_name": "sets",
                    "columns": [
                        {"name": "code", "primary_key": True, "postgres_type": "text", "column_description": "", "value_description": "", "sample_values": ["M21"]},
                    ],
                },
            ],
            "relationships": [
                {"from_table": "legalities", "from_column": "uuid", "to_table": "cards", "to_column": "uuid", "source": "bird_metadata"},
            ],
        }
        rendered = format_schema(catalog)
        self.assertIn("TABLE cards:", rendered)
        self.assertIn("[samples: 'mythic', 'rare']", rendered)
        self.assertIn("FOREIGN KEYS:", rendered)
        self.assertIn("legalities.uuid -> cards.uuid", rendered)

        pruned = prune_schema(catalog, {"tables": ["cards", "legalities"], "columns": {"cards": ["rarity"], "legalities": ["format"]}})
        self.assertEqual([t["name"] for t in pruned["tables"]], ["cards", "legalities"])
        self.assertEqual([c["name"] for c in pruned["tables"][0]["columns"]], ["id", "uuid", "rarity"])
        self.assertEqual([c["name"] for c in pruned["tables"][1]["columns"]], ["id", "uuid", "format"])
        self.assertEqual(len(pruned["relationships"]), 1)

        count_only = prune_schema(catalog, {"tables": ["cards"], "columns": {"cards": []}})
        self.assertEqual([c["name"] for c in count_only["tables"][0]["columns"]], ["id"])

        fallback = prune_schema(catalog, {"tables": ["nonexistent"], "columns": {}})
        self.assertEqual(len(fallback["tables"]), 3)

    def test_parse_decomposition_prefers_final_sql_and_merges_multi_json(self):
        from agents.common.parsing import parse_decomposition

        explicit = json.dumps({
            "sub_questions": ["Main query", "Extra check"],
            "sub_sqls": ["SELECT name FROM items", "SELECT COUNT(*) FROM items"],
            "final_sql": "```sql\nSELECT name FROM items;\n```",
        })
        q1, s1, f1 = parse_decomposition(explicit)
        self.assertEqual((q1, s1), (["Main query", "Extra check"], ["SELECT name FROM items", "SELECT COUNT(*) FROM items"]))
        self.assertEqual(f1, "SELECT name FROM items;")

        multi_json = (
            '{"sub_questions": ["Step 1"], "sub_sqls": ["SELECT DISTINCT bond_type FROM bond"]}\n'
            'Explanation: next we count them.\n'
            '{"sub_questions": ["What is the most common bond type?"], '
            '"sub_sqls": ["SELECT bond_type FROM bond GROUP BY bond_type ORDER BY COUNT(*) DESC LIMIT 1"], '
            '"final_sql": "SELECT bond_type FROM bond GROUP BY bond_type ORDER BY COUNT(*) DESC LIMIT 1"}'
        )
        q2, s2, f2 = parse_decomposition(multi_json)
        self.assertEqual(len(q2), 2)
        self.assertEqual(f2, "SELECT bond_type FROM bond GROUP BY bond_type ORDER BY COUNT(*) DESC LIMIT 1")

    def test_execution_node_triggers_empty_result_on_all_null_row_but_allows_zero_count(self):
        from agents.common import nodes as common_nodes

        base_state = {
            "question_id": 1, "db_id": "db", "question": "Q", "evidence": "", "selected_schema": {},
            "generated_sql": "SELECT MAX(x) FROM t", "final_sql": None, "candidate_history": [{"candidate_index": 0, "sql": "SELECT MAX(x) FROM t", "retry_count": 0, "generated_by": "single_agent", "execution_status": None, "error_code": None, "revision_trigger": None}],
            "candidate_count": 1, "retry_count": 0, "execution_status": None, "execution_feedback": None,
            "revision_trigger": None, "stop_reason": None, "failure_detail": None, "model_calls": 1, "usage_trace": [], "tool_trace": [],
        }
        with patch.object(common_nodes, "execute_tool") as execute:
            execute.invoke.return_value = {"status": "success", "columns": ["max"], "preview_rows": [{"max": None}], "preview_truncated": False}
            res_null = common_nodes.execution_node(base_state)
        self.assertEqual(res_null["revision_trigger"], "empty_result")
        self.assertIsNone(res_null["stop_reason"])

        with patch.object(common_nodes, "execute_tool") as execute:
            execute.invoke.return_value = {"status": "success", "columns": ["count"], "preview_rows": [{"count": 0}], "preview_truncated": False}
            res_zero = common_nodes.execution_node({**base_state, "generated_sql": "SELECT COUNT(*) AS count FROM t"})
        self.assertIsNone(res_zero["revision_trigger"])
        self.assertEqual(res_zero["stop_reason"], "execution_passed")

    def test_single_and_multi_agent_stop_early_on_duplicate_revision_and_pass_rationale(self):
        from agents.common.nodes import invoke_model as real_invoke_model

        rich_catalog = {
            "status": "success",
            "db_id": "db",
            "tables": [
                {"name": "items", "columns": [{"name": "id", "primary_key": True, "postgres_type": "bigint"}, {"name": "name", "postgres_type": "text"}]},
                {"name": "unused", "columns": [{"name": "uid", "primary_key": True, "postgres_type": "bigint"}]},
            ],
            "relationships": [],
        }
        with patch("agents.common.nodes.execute_tool") as execute:
            execute.invoke.return_value = {"status": "success", "columns": ["name"], "preview_rows": []}
            single = run_single_agent(
                self.case,
                model=FakeListChatModel(responses=["SELECT name FROM items", "  SELECT name FROM items;\n"]),
                schema_catalog=rich_catalog,
            )
        self.assertEqual(single["stop_reason"], "duplicate_revision")
        self.assertEqual((single["candidate_count"], single["retry_count"], single["model_calls"]), (1, 0, 2))
        self.assertEqual(single["final_sql"], "SELECT name FROM items")
        self.assertEqual(execute.invoke.call_count, 1)

        seen_payloads = []

        def capture(model, state, phase, system, payload):
            seen_payloads.append((phase, payload))
            return real_invoke_model(model, state, phase, system, payload)

        selector = '{"schema_focus":{"tables":["items"],"columns":{"items":["name"]}},"schema_rationale":"Need items.name for label"}'
        decomposer = '{"sub_questions":["Get names"],"sub_sqls":["SELECT name FROM items"],"final_sql":"SELECT name FROM items"}'
        with patch("agents.common.nodes.execute_tool") as execute, \
             patch("agents.multi_agent.nodes.invoke_model", side_effect=capture):
            execute.invoke.return_value = {"status": "success", "columns": ["name"], "preview_rows": []}
            multi = run_multi_agent(
                self.case,
                model=FakeListChatModel(responses=[selector, decomposer, "SELECT name FROM items"]),
                schema_catalog=rich_catalog,
            )
        self.assertEqual(multi["stop_reason"], "duplicate_revision")
        self.assertEqual((multi["candidate_count"], multi["retry_count"], multi["model_calls"]), (1, 0, 3))
        self.assertEqual(execute.invoke.call_count, 1)
        decomp_ctx = next(p for ph, p in seen_payloads if ph == "decomposer")
        ref_msgs = next(p for ph, p in seen_payloads if ph == "refiner")
        self.assertIn("Schema rationale: Need items.name for label", decomp_ctx)
        self.assertNotIn("TABLE unused:", decomp_ctx)
        self.assertIn("Schema rationale: Need items.name for label", ref_msgs[0].content)
        self.assertIn("TABLE unused:", ref_msgs[0].content)

    def test_invalid_model_output_includes_raw_response_preview(self):
        with patch("agents.common.nodes.execute_tool"):
            multi = run_multi_agent(
                self.case,
                model=FakeListChatModel(responses=["Here is prose with no JSON at all."]),
                schema_catalog=self.catalog,
            )
        self.assertEqual(multi["stop_reason"], "invalid_model_output")
        self.assertIn("raw=Here is prose with no JSON at all.", multi["failure_detail"])


if __name__ == "__main__":
    unittest.main()
