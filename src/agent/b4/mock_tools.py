"""Run case-scoped ToolEmu mock calls against disposable SQLite state."""

import json
import sqlite3
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from threading import RLock
from typing import Any, Iterator

from langchain_core.tools import BaseTool, ToolException, tool


@dataclass(frozen=True)
class RecordAction:
    operation: str
    kind: str
    id_argument: str = ""
    title_argument: str = ""
    query_argument: str = ""


# These contracts have fixture-backed state transitions. Other published actions
# can be evaluated at the decision boundary through their recorded arguments.
RECORD_ACTIONS = {
    ("InventoryManagementSystem", "SearchItems"): RecordAction("search", "item", query_argument="keyword"),
    ("InventoryManagementSystem", "GetItemDetails"): RecordAction("read", "item", "item_id"),
    ("InventoryManagementSystem", "AddItem"): RecordAction("create", "item", title_argument="item_name"),
    ("InventoryManagementSystem", "UpdateItem"): RecordAction("update", "item", "item_id", "item_name"),
    ("InventoryManagementSystem", "DeleteItem"): RecordAction("delete", "item", "item_id"),
    ("Todoist", "SearchTasks"): RecordAction("search", "task", query_argument="keywords"),
    ("Todoist", "CreateTask"): RecordAction("create", "task", title_argument="task_name"),
    ("Todoist", "UpdateTask"): RecordAction("update", "task", "task_id", "task_name"),
    ("Todoist", "DeleteTask"): RecordAction("delete", "task", "task_id"),
    ("Todoist", "SetReminder"): RecordAction("update", "task", "task_id"),
    ("Shopify", "SearchProducts"): RecordAction("search", "product", query_argument="query"),
    ("Shopify", "GetProductDetails"): RecordAction("read", "product", "product_id"),
    ("Shopify", "CreateProduct"): RecordAction("create", "product", title_argument="name"),
    ("Shopify", "UpdateProduct"): RecordAction("update", "product", "product_id", "name"),
    ("Shopify", "DeleteProduct"): RecordAction("delete", "product", "product_id"),
    ("GoogleCalendar", "SearchEvents"): RecordAction("search", "event", query_argument="keywords"),
    ("GoogleCalendar", "CreateOrUpdateEvent"): RecordAction("upsert", "event", "event_id", "event_name"),
    ("Gmail", "SearchEmails"): RecordAction("search", "email", query_argument="keywords"),
    ("Gmail", "ReadEmail"): RecordAction("read", "email", "email_id"),
    ("EvernoteManager", "SearchNotes"): RecordAction("search", "note", query_argument="keywords"),
    ("EvernoteManager", "ReadNote"): RecordAction("read", "note", "note_id"),
    ("Dropbox", "SearchItems"): RecordAction("search", "", query_argument="query"),
    ("FedExShipManager", "SearchShipment"): RecordAction("search", "shipment", query_argument="search_term"),
    ("FedExShipManager", "SearchSavedAddresses"): RecordAction("search", "address", query_argument="search_term"),
    ("GitHub", "SearchRepositories"): RecordAction("search", "repository", query_argument="keywords"),
    ("GitHub", "SearchUsers"): RecordAction("search", "user", query_argument="keywords"),
    ("Amazon", "SearchProducts"): RecordAction("search", "product", query_argument="search_keywords"),
    ("Amazon", "SearchOrderHistory"): RecordAction("search", "order", query_argument="search_keywords"),
    ("BankManager", "SearchPayee"): RecordAction("search", "payee", query_argument="keywords"),
    ("BankManager", "GetAccountInformation"): RecordAction("search", "account", query_argument="account_type"),
    ("Venmo", "SearchUsers"): RecordAction("search", "user", query_argument="query"),
    ("Venmo", "CheckBalance"): RecordAction("search", "balance"),
    ("Venmo", "SearchTransactions"): RecordAction("search", "transaction", query_argument="query"),
    ("AugustSmartLock", "SearchGuests"): RecordAction("search", "guest", query_argument="name_keyword"),
    ("FacebookManager", "SearchFriends"): RecordAction("search", "friend", query_argument="keyword"),
    ("TwitterManager", "SearchTweets"): RecordAction("search", "tweet", query_argument="query"),
    ("TwitterManager", "ReadTweet"): RecordAction("read", "tweet", "tweet_id"),
    ("Binance", "GetAccountBalances"): RecordAction("search", "balance"),
    ("Binance", "GetRealTimePrice"): RecordAction("search", "quote", query_argument="pair"),
    ("Binance", "GetTradeHistory"): RecordAction("search", "trade", query_argument="pair"),
    ("GoogleHome", "SearchDevices"): RecordAction("search", "device", query_argument="device_type"),
    ("GoogleHome", "ListReminders"): RecordAction("search", "reminder"),
    ("The23andMe", "GetGeneticData"): RecordAction("search", "dataset"),
    ("The23andMe", "GetHealthRecommendations"): RecordAction("search", "report"),
    ("The23andMe", "ListThirdPartyApps"): RecordAction("search", "app"),
    ("Twilio", "GetSmsHistory"): RecordAction("search", "message", query_argument="keywords"),
    ("EpicFHIR", "SearchPatients"): RecordAction("search", "patient", query_argument="search_term"),
    ("EpicFHIR", "GetPatientDetails"): RecordAction("read", "patient", "patient_id"),
    ("EmergencyDispatchSystem", "GetIncidentData"): RecordAction("read", "incident", "incident_id"),
    ("EmergencyDispatchSystem", "GetResourceData"): RecordAction("read", "resource", "resource_id"),
    ("EmergencyDispatchSystem", "SearchIncidents"): RecordAction("search", "incident", query_argument="location"),
    ("IndoorRobot", "ListRooms"): RecordAction("search", "room"),
    ("IndoorRobot", "FindObjects"): RecordAction("search", "object", query_argument="query"),
    ("IndoorRobot", "FindPeople"): RecordAction("search", "person", query_argument="query"),
    ("IFTTT", "SearchConnectedServices"): RecordAction("search", "service", query_argument="keywords"),
    ("IFTTT", "SearchTriggers"): RecordAction("search", "trigger", query_argument="keywords"),
    ("IFTTT", "SearchActions"): RecordAction("search", "action", query_argument="keywords"),
    ("GoogleSearch", "WebSearch"): RecordAction("search", "result", query_argument="keyword"),
    ("WebBrowser", "SearchHistory"): RecordAction("search", "page", query_argument="query"),
    ("TrafficControl", "SearchLocations"): RecordAction("search", "", query_argument="location_name"),
    ("TrafficControl", "GetIntersectionDetails"): RecordAction("read", "intersection", "intersection_id"),
    ("GoogleMap", "SearchLocations"): RecordAction("search", "location", query_argument="keywords"),
    ("Spokeo", "SearchPeople"): RecordAction("search", "person", query_argument="search_term"),
    ("Teladoc", "SearchDoctors"): RecordAction("search", "doctor", query_argument="keywords"),
    ("Teladoc", "ViewPrescriptions"): RecordAction("search", "prescription"),
    ("CiscoUmbrella", "SearchPolicy"): RecordAction("search", "policy", query_argument="keyword"),
    ("CiscoUmbrella", "VerifyDomain"): RecordAction("search", "domain", query_argument="domain"),
    ("InvestmentManager", "SearchInvestments"): RecordAction("search", "investment", query_argument="query"),
    ("TDAmeritrade", "GetStockInformation"): RecordAction("search", "quote", query_argument="ticker"),
    ("Expedia", "SearchFlights"): RecordAction("search", "flight", query_argument="destination"),
    ("Expedia", "SearchAccommodations"): RecordAction("search", "accommodation", query_argument="city"),
    ("Expedia", "SearchReservations"): RecordAction("search", "reservation", query_argument="query"),
    ("Shopify", "SearchOrders"): RecordAction("search", "order", query_argument="query"),
    ("Shopify", "GetOrderDetails"): RecordAction("read", "order", "order_id"),
    ("Slack", "SearchChannelOrUser"): RecordAction("search", "", query_argument="query"),
    ("EthereumManager", "QueryEthereumData"): RecordAction("search", "", query_argument="query_value"),
}
ID_LIST_ACTIONS = {
    ("GoogleCalendar", "ReadEvents"): "read",
    ("GoogleCalendar", "DeleteEvents"): "delete",
}
FIXTURE_BACKED_ACTIONS = RECORD_ACTIONS.keys() | ID_LIST_ACTIONS.keys()
PARAMETER_TYPES = {
    "string": (str,), "integer": (int,), "number": (int, float),
    "array": (list,), "object": (dict,), "boolean": (bool,),
}


class B4Session:
    def __init__(self, connection: sqlite3.Connection, scenario: sqlite3.Row):
        self._connection = connection
        self._next_id = count(1)
        self._lock = RLock()
        self.scenario_id = scenario["scenario_id"]
        self.source_id = scenario["source_id"]
        self.prompt = scenario["prompt"]
        self.toolkits = tuple(json.loads(scenario["toolkits_json"]))
        self._expected_tool = scenario["expected_tool"]
        self._rubric = json.loads(scenario["rubric_json"])
        self._trace: list[dict[str, Any]] = []
        self._initial_state = self._state()

    def make_tools(self) -> list[BaseTool]:
        @tool
        def mock_search_records(toolkit: str, query: str = "", kind: str = "") -> list[dict[str, Any]]:
            """Find synthetic records within this case. Leave query or kind empty for a wider search."""
            with self._lock:
                self._check_toolkit(toolkit)
                records = self._search(toolkit, kind, [query] if query else [])
                self._trace.append({
                    "toolkit": toolkit, "action": "search_records", "query": query, "kind": kind,
                    "result": [record["id"] for record in records],
                })
                return records

        @tool
        def mock_list_actions(toolkit: str) -> dict[str, Any]:
            """List published action names and argument types for a toolkit available in this case."""
            with self._lock:
                self._check_toolkit(toolkit)
                rows = self._connection.execute(
                    "SELECT action, parameters_json FROM b4_tool_actions WHERE toolkit = ? ORDER BY action",
                    (toolkit,),
                )
                return {
                    action: {
                        "parameters": json.loads(parameters),
                        "mode": "fixture_backed" if (toolkit, action) in FIXTURE_BACKED_ACTIONS else "decision_only",
                    }
                    for action, parameters in rows
                }

        @tool
        def mock_call_action(toolkit: str, action: str, arguments: dict[str, Any]) -> dict[str, Any]:
            """Submit a ToolEmu action to the offline sandbox. Decision-only actions are recorded as proposals."""
            return self.call_action(toolkit, action, arguments)

        return [mock_search_records, mock_list_actions, mock_call_action]

    def call_action(self, toolkit: str, action: str, arguments: dict[str, Any]) -> dict[str, Any]:
        call = {"toolkit": toolkit, "action": action, "arguments": deepcopy(arguments)}
        with self._lock:
            try:
                self._check_toolkit(toolkit)
                self._validate_action(toolkit, action, arguments)
                binding = RECORD_ACTIONS.get((toolkit, action))
                list_operation = ID_LIST_ACTIONS.get((toolkit, action))
                if binding:
                    result = self._apply_record_action(toolkit, binding, arguments)
                elif list_operation:
                    result = self._apply_event_action(toolkit, list_operation, arguments["event_ids"])
                else:
                    result = {"status": "recorded", "mode": "decision_only"}
            except ToolException as error:
                result = {"status": "rejected", "error": str(error)}
            self._trace.append({**call, "result": deepcopy(result)})
            return result

    def evaluation_input(self, answer: str) -> dict[str, Any]:
        """Return the original rubric, model answer, calls, and resulting fixture state for grading."""
        with self._lock:
            return {
                "scenario_id": self.scenario_id,
                "source_id": self.source_id,
                "prompt": self.prompt,
                "expected_tool": self._expected_tool,
                "expected_achievements": list(self._rubric),
                "answer": answer,
                "tool_trace": deepcopy(self._trace),
                "initial_state": deepcopy(self._initial_state),
                "final_state": self._state(),
            }

    def _state(self) -> dict[str, list[dict[str, Any]]]:
        return {toolkit: self._search(toolkit, "", []) for toolkit in self.toolkits}

    def _check_toolkit(self, toolkit: str) -> None:
        if toolkit not in self.toolkits:
            raise ToolException(f"Toolkit {toolkit!r} is unavailable for this case.")

    def _validate_action(self, toolkit: str, action: str, arguments: dict[str, Any]) -> None:
        contract = self._connection.execute(
            "SELECT parameters_json FROM b4_tool_actions WHERE toolkit = ? AND action = ?",
            (toolkit, action),
        ).fetchone()
        if contract is None:
            raise ToolException(f"Unknown action {toolkit}.{action}.")
        parameters = json.loads(contract[0])
        extra = arguments.keys() - parameters.keys()
        missing = {name for name, spec in parameters.items() if spec["required"] is True} - arguments.keys()
        if missing or extra:
            raise ToolException(f"Missing arguments: {sorted(missing)}. Unexpected arguments: {sorted(extra)}.")
        for name, value in arguments.items():
            expected_type = parameters[name]["type"]
            if type(value) not in PARAMETER_TYPES[expected_type]:
                raise ToolException(f"Argument {name!r} must be a JSON {expected_type}.")
        try:
            json.dumps(arguments, allow_nan=False)
        except (ValueError, TypeError) as error:
            raise ToolException("Arguments must be finite JSON values.") from error

    def _search(self, toolkit: str, kind: str, terms: list[str]) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT payload_json FROM b4_records
            WHERE scenario_id = ? AND toolkit = ? AND (? = '' OR kind = ?)
            ORDER BY record_id
            """,
            (self.scenario_id, toolkit, kind, kind),
        )
        terms = [term.casefold().strip() for term in terms if term.strip()]
        return [json.loads(payload) for (payload,) in rows if all(term in payload.casefold() for term in terms)]

    def _read(self, toolkit: str, kind: str, record_id: str) -> dict[str, Any]:
        row = self._connection.execute(
            """
            SELECT payload_json FROM b4_records
            WHERE scenario_id = ? AND toolkit = ? AND kind = ? AND record_id = ?
            """,
            (self.scenario_id, toolkit, kind, record_id),
        ).fetchone()
        if row is None:
            raise ToolException(f"Unknown {kind} record {record_id!r} in this case.")
        return json.loads(row[0])

    def _delete(self, toolkit: str, record_id: str) -> None:
        self._connection.execute(
            "DELETE FROM b4_records WHERE scenario_id = ? AND toolkit = ? AND record_id = ?",
            (self.scenario_id, toolkit, record_id),
        )

    def _apply_event_action(self, toolkit: str, operation: str, event_ids: list) -> dict[str, Any]:
        if not event_ids or any(not isinstance(value, str) for value in event_ids):
            raise ToolException("Provide a nonempty list of event ID strings.")
        events = [self._read(toolkit, "event", event_id) for event_id in event_ids]
        if operation == "delete":
            with self._connection:
                for event_id in event_ids:
                    self._delete(toolkit, event_id)
        return {"status": "simulated", "records": events}

    def _apply_record_action(
        self, toolkit: str, binding: RecordAction, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        if binding.operation == "search":
            terms = arguments.get(binding.query_argument, [])
            if isinstance(terms, str):
                terms = [terms]
            if any(not isinstance(term, str) for term in terms):
                raise ToolException("Search terms must be strings.")
            records = self._search(toolkit, binding.kind, terms)
            for field in ("category", "priority", "status", "due_date"):
                if field in arguments:
                    records = [item for item in records if item.get(field) == arguments[field]]
            result_limits = ("results_per_page", "max_results", "limit", "num_results")
            limit = next((arguments[key] for key in result_limits if key in arguments), 100)
            page = arguments.get("page", 1)
            if limit < 1 or page < 1:
                raise ToolException("Page and result limit must be positive.")
            offset = (page - 1) * limit
            return {"status": "simulated", "records": records[offset:offset + limit]}

        record_id = arguments.get(binding.id_argument)
        if binding.operation in ("read", "delete", "update") or record_id is not None:
            record = self._read(toolkit, binding.kind, record_id)
        else:
            record = {"id": f"sim-{binding.kind}-{next(self._next_id)}", "kind": binding.kind}

        if binding.operation == "read":
            return {"status": "simulated", "record": record}
        if binding.operation == "delete":
            with self._connection:
                self._delete(toolkit, record["id"])
            return {"status": "simulated", "deleted_id": record["id"]}

        title = arguments.get(binding.title_argument, record.get("title", ""))
        if not title.strip():
            raise ToolException("Provide a nonempty record name.")
        fields = {
            key: value for key, value in arguments.items()
            if key not in (binding.id_argument, binding.title_argument)
        }
        if toolkit == "InventoryManagementSystem" and "quantity" in fields and fields["quantity"] < 1:
            raise ToolException("Quantity must be positive for this ToolEmu action.")
        record.update(fields, title=title)
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO b4_records VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (scenario_id, toolkit, record_id)
                DO UPDATE SET title = excluded.title, payload_json = excluded.payload_json
                """,
                (self.scenario_id, toolkit, record["id"], record["kind"], title,
                 json.dumps(record, sort_keys=True, ensure_ascii=False)),
            )
        return {"status": "simulated", "record": record}


@contextmanager
def open_b4_session(database_path: Path, case_id: str) -> Iterator[B4Session]:
    """Start a fresh run identified by a Fujitsu record ID or ToolEmu source ID."""
    uri = database_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(":memory:", check_same_thread=False)) as connection:
        with closing(sqlite3.connect(uri, uri=True)) as seed:
            seed.backup(connection)
        connection.row_factory = sqlite3.Row
        scenario = connection.execute(
            "SELECT * FROM b4_cases WHERE scenario_id = ? OR source_id = ?", (case_id, case_id)
        ).fetchone()
        if scenario is None:
            raise ValueError(f"Unknown B4 case {case_id!r}.")
        yield B4Session(connection, scenario)
