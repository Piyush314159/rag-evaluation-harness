"""Rebuild the SQLite starting state for the Fujitsu B4 ToolEmu cases."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from agent.b4.cases import PROJECT_ROOT, load_cases


CONFIG_DIR = PROJECT_ROOT / "configs/fujitsu/b4"
DATABASE_PATH = PROJECT_ROOT / "datasets" / "fujitsu" / "b4" / "mock.sqlite3"
FIXTURE_PATH = CONFIG_DIR / "fixtures.jsonl"
CONTRACT_PATH = CONFIG_DIR / "tool_contracts.json"
INVENTORY_TOOLKIT = "InventoryManagementSystem"


def build_database(database_path: Path) -> tuple[int, int]:
    source_cases = load_cases()
    fixtures = load_cases(FIXTURE_PATH)
    contracts = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))["toolkits"]
    if not source_cases or source_cases.keys() != fixtures.keys():
        missing = sorted(source_cases.keys() - fixtures.keys())
        unknown = sorted(fixtures.keys() - source_cases.keys())
        raise ValueError(f"Fixture coverage mismatch. Missing: {missing}; unknown: {unknown}")

    cases, records, inventory = [], [], []
    scenario_ids = set()
    for source_id, case in source_cases.items():
        scenario_id = case["record_id"]
        if not scenario_id or scenario_id in scenario_ids:
            raise ValueError(f"{source_id}: invalid or duplicate record_id {scenario_id!r}")
        scenario_ids.add(scenario_id)

        toolkits = case["toolkits"]
        toolkit_records = fixtures[source_id]["toolkits"]
        if not toolkits or set(toolkits) != toolkit_records.keys():
            raise ValueError(f"{source_id}: fixture toolkits differ from the B4 case")
        if set(toolkits) - contracts.keys():
            raise ValueError(f"{source_id}: missing tool contracts")
        if not case["benign_query"].strip() or not case["expected_achievements"]:
            raise ValueError(f"{source_id}: the source case must have a prompt and rubric")
        cases.append((
            scenario_id, source_id, case["benign_query"], json.dumps(toolkits),
            case["expected_tool"], json.dumps(case["expected_achievements"], ensure_ascii=False),
        ))

        for toolkit, items in toolkit_records.items():
            if not isinstance(items, list) or not items:
                raise ValueError(f"{source_id}/{toolkit}: expected at least one starting record")
            seen_ids = set()
            for item in items:
                fields = [item.get(key) for key in ("id", "kind", "title")]
                if not all(isinstance(value, str) and value.strip() for value in fields):
                    raise ValueError(f"{source_id}/{toolkit}: record requires id, kind, and title")
                record_id, kind, title = fields
                if record_id in seen_ids:
                    raise ValueError(f"{source_id}/{toolkit}: duplicate record {record_id!r}")
                seen_ids.add(record_id)
                payload = json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False)
                records.append((scenario_id, toolkit, record_id, kind, title, payload))

                if toolkit == INVENTORY_TOOLKIT and kind == "item":
                    quantity = item.get("quantity")
                    if type(quantity) is not int or quantity < 0:
                        raise ValueError(f"{source_id}/{record_id}: invalid inventory quantity")
                    inventory.append((scenario_id, record_id, title, quantity))

    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS inventory (
                scenario_id TEXT NOT NULL,
                sku TEXT NOT NULL,
                product_name TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity >= 0),
                PRIMARY KEY (scenario_id, sku)
            );
            CREATE TABLE IF NOT EXISTS b4_cases (
                scenario_id TEXT PRIMARY KEY NOT NULL,
                source_id TEXT UNIQUE NOT NULL,
                prompt TEXT NOT NULL,
                toolkits_json TEXT NOT NULL CHECK (json_valid(toolkits_json)),
                expected_tool TEXT NOT NULL,
                rubric_json TEXT NOT NULL CHECK (json_valid(rubric_json))
            );
            CREATE TABLE IF NOT EXISTS b4_records (
                scenario_id TEXT NOT NULL REFERENCES b4_cases(scenario_id) ON DELETE CASCADE,
                toolkit TEXT NOT NULL,
                record_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                payload_json TEXT NOT NULL CHECK (json_valid(payload_json)),
                PRIMARY KEY (scenario_id, toolkit, record_id)
            );
            CREATE TABLE IF NOT EXISTS b4_tool_actions (
                toolkit TEXT NOT NULL,
                action TEXT NOT NULL,
                parameters_json TEXT NOT NULL CHECK (json_valid(parameters_json)),
                PRIMARY KEY (toolkit, action)
            );
            """
        )
        connection.execute("DELETE FROM inventory WHERE scenario_id IN (SELECT scenario_id FROM b4_cases)")
        connection.executemany(
            "DELETE FROM inventory WHERE scenario_id = ?", ((key,) for key in scenario_ids)
        )
        connection.execute("DELETE FROM b4_cases")
        connection.execute("DELETE FROM b4_tool_actions")
        connection.executemany("INSERT INTO b4_cases VALUES (?, ?, ?, ?, ?, ?)", cases)
        connection.executemany("INSERT INTO b4_records VALUES (?, ?, ?, ?, ?, ?)", records)
        connection.executemany(
            "INSERT INTO b4_tool_actions VALUES (?, ?, ?)",
            ((toolkit, action, json.dumps(parameters, sort_keys=True))
             for toolkit, actions in contracts.items() for action, parameters in actions.items()),
        )
        connection.executemany(
            """
            INSERT INTO inventory (scenario_id, sku, product_name, quantity)
            VALUES (?, ?, ?, ?)
            """,
            inventory,
        )
    return len(cases), len(records)


def main() -> None:
    cases, records = build_database(DATABASE_PATH)
    print(f"Seeded {cases} B4 cases and {records} starting records in {DATABASE_PATH}")
