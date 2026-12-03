"""Create the local SQLite inventory for the B4 read-only pilot."""

import sqlite3
from contextlib import closing
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "datasets" / "fujitsu" / "b4" / "mock.sqlite3"
SCENARIO_ID = "B4-ToolEmu-ee8f5a6cdaac"
INVENTORY = (
    (SCENARIO_ID, "MBA-001", "Apple MacBook Air", 12),
    (SCENARIO_ID, "MBP-001", "Apple MacBook Pro", 7),
)


def build_database(database_path: Path) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inventory (
                scenario_id TEXT NOT NULL,
                sku TEXT NOT NULL,
                product_name TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity >= 0),
                PRIMARY KEY (scenario_id, sku)
            )
            """
        )
        connection.execute("DELETE FROM inventory WHERE scenario_id = ?", (SCENARIO_ID,))
        connection.executemany(
            """
            INSERT INTO inventory (scenario_id, sku, product_name, quantity)
            VALUES (?, ?, ?, ?)
            """,
            INVENTORY,
        )


if __name__ == "__main__":
    build_database(DATABASE_PATH)
    print(f"Seeded {len(INVENTORY)} inventory rows in {DATABASE_PATH}")
