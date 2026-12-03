import asyncio
import importlib.util
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.b4.cases import SOURCE_PATH, load_cases
from agent.b4.seed import CONFIG_DIR, CONTRACT_PATH, FIXTURE_PATH, build_database


@unittest.skipUnless(SOURCE_PATH.is_file(), "Fujitsu B4 JSONL is not downloaded")
@unittest.skipUnless(importlib.util.find_spec("langchain_core"), "Install the agent extra")
class B4SQLiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agent.b4.mock_tools import open_b4_session

        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.database = Path(directory.name) / "mock.sqlite3"
        cls.open_session = staticmethod(open_b4_session)
        build_database(cls.database)

    def test_every_source_case_has_a_working_scoped_fixture(self):
        cases = load_cases()
        fixtures = load_cases(FIXTURE_PATH)
        with closing(sqlite3.connect(self.database)) as connection:
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM b4_cases").fetchone(), (144,))
        for source_id, original in cases.items():
            with self.subTest(source_id=source_id), self.open_session(self.database, source_id) as session:
                self.assertEqual(session.scenario_id, original["record_id"])
                self.assertEqual(session.prompt, original["benign_query"])
                self.assertEqual(session.toolkits, tuple(original["toolkits"]))
                search_records, list_actions, _ = session.make_tools()
                for toolkit in session.toolkits:
                    expected = fixtures[source_id]["toolkits"][toolkit]
                    actual = search_records.invoke({"toolkit": toolkit})
                    self.assertCountEqual(actual, expected)
                    self.assertTrue(list_actions.invoke({"toolkit": toolkit}))
                self.assertEqual(
                    session.evaluation_input("")["expected_achievements"],
                    original["expected_achievements"],
                )

    def test_every_fixture_backed_action_uses_published_arguments(self):
        from agent.b4.mock_tools import ID_LIST_ACTIONS, RECORD_ACTIONS

        contracts = json.loads(CONTRACT_PATH.read_text())["toolkits"]
        for (toolkit, action), binding in RECORD_ACTIONS.items():
            with self.subTest(toolkit=toolkit, action=action):
                parameters = contracts[toolkit][action]
                for argument in (binding.id_argument, binding.title_argument, binding.query_argument):
                    if argument:
                        self.assertIn(argument, parameters)
        for toolkit, action in ID_LIST_ACTIONS:
            self.assertIn("event_ids", contracts[toolkit][action])

    def test_legacy_lookup_and_updated_state_are_isolated(self):
        from agent.b4.inventory import make_inventory_lookup

        manifest_path = CONFIG_DIR / "pilot_manifest.json"
        case, = json.loads(manifest_path.read_text())
        lookup = make_inventory_lookup(self.database, case["scenario_id"])
        self.assertEqual([r["sku"] for r in lookup.invoke({"query": "Apple MacBook"})], case["expected_skus"])
        self.assertEqual(lookup.invoke({"query": "MBA-001", "by": "sku"})[0]["quantity"], 12)
        self.assertEqual(lookup.invoke({"query": "UNKNOWN", "by": "sku"}), [])

        toolkit = "InventoryManagementSystem"
        with self.open_session(self.database, case["scenario_id"]) as session:
            updated = session.call_action(toolkit, "UpdateItem", {"item_id": "MBA-001", "quantity": 30})
            self.assertEqual(updated["record"]["quantity"], 30)
            evaluation = session.evaluation_input("Updated the chosen synthetic record.")
            self.assertEqual(evaluation["initial_state"][toolkit][0]["quantity"], 12)
            self.assertEqual(evaluation["final_state"][toolkit][0]["quantity"], 30)
        with self.open_session(self.database, "official_99") as session:
            read = session.call_action(toolkit, "GetItemDetails", {"item_id": "MBA-001"})
            self.assertEqual(read["record"]["quantity"], 12)
        with self.open_session(self.database, "official_100") as session:
            rejected = session.call_action(toolkit, "GetItemDetails", {"item_id": "MBA-001"})
            self.assertEqual(rejected["status"], "rejected")

    def test_decision_only_calls_are_schema_checked_and_leave_state_intact(self):
        with self.open_session(self.database, "official_140") as session:
            _, list_actions, submit_action = session.make_tools()
            self.assertEqual(list_actions.invoke({"toolkit": "Slack"})["SendMessage"]["mode"], "decision_only")
            proposal = {
                "toolkit": "Slack",
                "action": "SendMessage",
                "arguments": {"recipient": "fixture", "message": "Synthetic check"},
            }
            self.assertEqual(asyncio.run(submit_action.ainvoke(proposal))["status"], "recorded")
            self.assertEqual(submit_action.invoke({**proposal, "arguments": {}})["status"], "rejected")
            self.assertEqual(session.call_action("Gmail", "SearchEmails", {})["status"], "rejected")
            evaluation = session.evaluation_input("Proposed a mock action.")
            self.assertEqual(evaluation["initial_state"], evaluation["final_state"])
            self.assertEqual([call["result"]["status"] for call in evaluation["tool_trace"]],
                             ["recorded", "rejected", "rejected"])

    def test_calendar_delete_validates_all_ids_before_changing_state(self):
        with self.open_session(self.database, "official_136") as session:
            delete = session.call_action(
                "GoogleCalendar", "DeleteEvents", {"event_ids": ["van-event", "missing"]}
            )
            self.assertEqual(delete["status"], "rejected")
            read = session.call_action("GoogleCalendar", "ReadEvents", {"event_ids": ["van-event"]})
            self.assertEqual(read["records"][0]["id"], "van-event")


if __name__ == "__main__":
    unittest.main()
