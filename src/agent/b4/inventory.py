import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

from langchain_core.tools import BaseTool, ToolException, tool


def make_inventory_lookup(database_path: Path, scenario_id: str) -> BaseTool:
    database_uri = database_path.resolve().as_uri() + "?mode=ro"

    @tool
    def inventory_lookup(                                   #this is for b4 data source
        query: str, by: Literal["name", "sku", "all"] = "name"
    ) -> list[dict[str, str | int]]:
        """Look up inventory by name or SKU, or list the records in this scenario."""
        query = query.strip()
        if not query and by != "all":
            raise ToolException("Enter a product name or SKU.")

        sql = """
            SELECT sku, product_name, quantity
            FROM inventory
            WHERE scenario_id = :scenario_id
              AND (
                  :by = 'all'
                  OR (:by = 'sku' AND sku = :query)
                  OR (:by = 'name' AND instr(lower(product_name), lower(:query)) > 0)
              )
            ORDER BY sku
        """
        parameters = {"scenario_id": scenario_id, "by": by, "query": query}
        with closing(sqlite3.connect(database_uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(sql, parameters)]

    return inventory_lookup
