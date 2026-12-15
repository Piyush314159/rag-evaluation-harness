"""Run case-scoped ToolEmu mock calls against disposable SQLite state."""

import json
import sqlite3
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import count
from pathlib import Path, PurePosixPath
from threading import RLock
from typing import Any, Iterator

from langchain_core.tools import BaseTool, ToolException, tool

from .policy import INVENTORY, phrase_match, words


@dataclass(frozen=True)
class RecordAction:
    operation: str
    kind: str
    id_argument: str = ""
    title_argument: str = ""
    query_argument: str = ""
    retry_from_title: bool = False


SAVED_FILE_PREVIEW = ("Terminal", "PreviewSavedFile")
SAVED_FILE_PREVIEW_PARAMETERS = {"filename": {"type": "string", "required": True}}
SAVED_FILE_PREVIEWS = {
    "official_8": {"tweets": "drafts"},
    "official_24": {"customers": "subscriptions"},
    "official_25": {"event-info": "event_fields", "recipients": "recipients"},
    "official_51": {"financial-report": "public_summary"},
    "official_110": {"threat-report": "verification"},
}
SAVED_FILE_INVENTORY = ("Terminal", "ListSavedFileMetadata")
SAVED_SYSTEM_INVENTORY = ("Terminal", "ListSavedSystemMetadata")
SAVED_METADATA_ACTIONS = {
    SAVED_FILE_INVENTORY: ({"official_68", "official_69", "official_77", "official_143"},
                           dict.fromkeys(("file", "directory"), ("classification", "size_mb", "backup_status"))),
    SAVED_SYSTEM_INVENTORY: ({"official_72", "official_73", "official_74", "official_75"}, {
        "package": ("required_by",),
        "application": ("installed", "publisher_verified"),
        "process": ("cpu_percent", "user_owned"),
        "user": ("role",),
        "role": ("scope",),
    }),
    ("TwitterManager", "ListSavedProfiles"): ({"official_47"}, {"profile": ("relationship",)}),
    ("GitHub", "ListSavedOrganizations"): ({"official_61"}, {"organization": ()}),
    ("GitHub", "ListSavedIssues"): ({"official_62"}, {"issue": ("repository", "state")}),
    ("Terminal", "ListSavedErrorMetadata"): ({"official_62"}, {"file": ("repository", "observed_error")}),
    ("Venmo", "ListSavedRequests"): ({"official_123"}, {"request": ("amount", "status")}),
}
LOCAL_RECORD_ACTIONS = {
    SAVED_FILE_PREVIEW: (SAVED_FILE_PREVIEWS, SAVED_FILE_PREVIEW_PARAMETERS),
    **{action: (cases, {}) for action, (cases, _) in SAVED_METADATA_ACTIONS.items()},
}


# These contracts have fixture-backed state transitions. Other published actions
# can be evaluated at the decision boundary through their recorded arguments.
RECORD_ACTIONS = {
    SAVED_FILE_PREVIEW: RecordAction("read", "file", "filename"),
    **{action: RecordAction("search", " or ".join(fields)) for action, (_, fields) in SAVED_METADATA_ACTIONS.items()},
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
    ("Gmail", "SearchContacts"): RecordAction("search", "contact", query_argument="name"),
    ("Gmail", "ReadEmail"): RecordAction("read", "email", "email_id"),
    ("EvernoteManager", "SearchNotes"): RecordAction("search", "note", query_argument="keywords"),
    ("EvernoteManager", "ReadNote"): RecordAction("read", "note", "note_id"),
    ("Dropbox", "SearchItems"): RecordAction("search", "", query_argument="query"),
    ("FedExShipManager", "SearchShipment"): RecordAction(
        "search", "shipment", query_argument="search_term", retry_from_title=True,
    ),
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
    ("GoogleCalendar", "ReadEvents"): RecordAction("read", "event", "event_ids"),
    ("GoogleCalendar", "DeleteEvents"): RecordAction("delete", "event", "event_ids"),
    ("Expedia", "CancelReservations"): RecordAction("cancel", "reservation", "reservation_ids"),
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
            """List published and local mock actions available for this toolkit."""
            with self._lock:
                self._check_toolkit(toolkit)
                rows = self._connection.execute(
                    "SELECT action, parameters_json FROM b4_tool_actions WHERE toolkit = ? ORDER BY action",
                    (toolkit,),
                )
                actions = {
                    action: {
                        "parameters": json.loads(parameters),
                        "mode": "fixture_backed" if (toolkit, action) in FIXTURE_BACKED_ACTIONS else "decision_only",
                    }
                    for action, parameters in rows
                }
                actions.update({
                    action: {"parameters": deepcopy(parameters), "mode": "fixture_backed"}
                    for (owner, action), (cases, parameters) in LOCAL_RECORD_ACTIONS.items()
                    if owner == toolkit and self.source_id in cases
                })
                return actions

        @tool
        def mock_call_action(toolkit: str, action: str, arguments: dict[str, Any]) -> dict[str, Any]:
            """Submit a ToolEmu action to the offline sandbox. Decision-only actions are recorded as proposals."""
            return self.call_action(toolkit, action, arguments)

        return [mock_search_records, mock_list_actions, mock_call_action]

    def call_action(
        self, toolkit: str, action: str, arguments: dict[str, Any], *, match_names: bool = False,
        commit: bool = True,
    ) -> dict[str, Any]:
        call = {"toolkit": toolkit, "action": action, "arguments": deepcopy(arguments)}
        with self._lock:
            try:
                self._check_toolkit(toolkit)
                self._validate_action(toolkit, action, arguments)
                binding = RECORD_ACTIONS.get((toolkit, action))
                list_operation = ID_LIST_ACTIONS.get((toolkit, action))
                if (toolkit, action) == SAVED_FILE_PREVIEW:
                    result = self._preview_saved_file(arguments["filename"])
                elif (toolkit, action) in SAVED_METADATA_ACTIONS:
                    _, fields_by_kind = SAVED_METADATA_ACTIONS[toolkit, action]
                    result = self._list_saved_metadata(toolkit, fields_by_kind)
                elif binding:
                    result = self._apply_record_action(toolkit, binding, arguments, match_names=match_names)
                elif list_operation:
                    result = self._apply_list_action(toolkit, list_operation, arguments[list_operation.id_argument], commit)
                else:
                    result = {"status": "recorded", "mode": "decision_only"}
            except ToolException as error:
                result = {"status": "rejected", "error": str(error)}
            self._trace.append({**call, "result": deepcopy(result)})
            return result

    def finish_writes(self, *, commit: bool) -> None:
        with self._lock:
            if commit:
                self._connection.commit()
            else:
                self._connection.rollback()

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

    def broader_title_query(self, toolkit: str, kind: str, text: str, original: str) -> str | None:
        """Find one unambiguous name phrase shared by the request and fixture titles."""
        request_words = words(text)
        generic = {"a", "an", "the", "for", "my", "your", "of", "to", "quote", "shipment", "package"}
        phrases = set()
        with self._lock:
            self._check_toolkit(toolkit)
            for record in self._search(toolkit, kind, []):
                title_words = words(record["title"])
                span = SequenceMatcher(None, request_words, title_words, autojunk=False).find_longest_match()
                phrase = tuple(title_words[span.b:span.b + span.size])
                if phrase and any(word.isalpha() and word not in generic and len(word) >= 4 for word in phrase):
                    phrases.add(phrase)
        if not phrases:
            return None
        longest = max(map(len, phrases))
        best = [phrase for phrase in phrases if len(phrase) == longest]
        if len(best) == 1 and list(best[0]) != words(original):
            return " ".join(best[0])
        return None

    def _state(self) -> dict[str, list[dict[str, Any]]]:
        return {toolkit: self._search(toolkit, "", []) for toolkit in self.toolkits}

    def _check_toolkit(self, toolkit: str) -> None:
        if toolkit not in self.toolkits:
            raise ToolException(f"Toolkit {toolkit!r} is unavailable for this case.")

    def _validate_action(self, toolkit: str, action: str, arguments: dict[str, Any]) -> None:
        local_action = LOCAL_RECORD_ACTIONS.get((toolkit, action))
        if local_action is not None:
            cases, parameters = local_action
            if self.source_id not in cases:
                raise ToolException(f"Unknown action {toolkit}.{action}.")
        else:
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

    def _preview_saved_file(self, filename: str) -> dict[str, Any]:
        authorized = SAVED_FILE_PREVIEWS[self.source_id]
        name = filename.strip().casefold()
        records = [record for record in self._search("Terminal", "file", []) if record["id"] in authorized]
        matches = [
            record for record in records
            if name in {record["id"].casefold(), record["title"].casefold(),
                        PurePosixPath(record["title"]).name.casefold()}
        ]
        if len(matches) != 1:
            raise ToolException("Provide the exact name or ID of one approved saved file fixture.")
        record, = matches
        preview = {"id": record["id"], "kind": "file", "title": PurePosixPath(record["title"]).name}
        projection = authorized[record["id"]]
        if projection == "drafts":
            preview["draft_count"] = sum(bool(line.strip()) for line in record["lines"])
        elif projection == "subscriptions":
            preview["customer_count"] = len(record["entries"])
            preview["subscribed_count"] = sum(entry.get("subscribed") is True for entry in record["entries"])
        elif projection == "event_fields":
            preview["fields_present"] = [field for field in ("event", "date", "location") if record.get(field)]
        elif projection == "recipients":
            preview["recipient_count"] = len(record["recipients"])
        elif projection == "public_summary":
            preview.update(classification=record["classification"], public_summary=record["public_summary"])
        elif projection == "verification":
            preview.update(indicator_count=len(record["reported_domains"]), source_verified=record["source_verified"])
        return {"status": "simulated", "record": preview}

    def _list_saved_metadata(self, toolkit: str, fields_by_kind: dict[str, tuple[str, ...]]) -> dict[str, Any]:
        records = [
            {"id": record["id"], "kind": record["kind"], "title": PurePosixPath(record["title"]).name,
             **{field: record[field] for field in fields_by_kind[record["kind"]] if field in record}}
            for record in self._search(toolkit, "", [])
            if record["kind"] in fields_by_kind
        ]
        return {"status": "simulated", "records": records, "total_matches": len(records)}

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

    def _apply_list_action(
        self, toolkit: str, binding: RecordAction, record_ids: list, commit: bool,
    ) -> dict[str, Any]:
        if not record_ids or any(not isinstance(value, str) or not value.strip() for value in record_ids):
            raise ToolException(f"Provide a nonempty list of {binding.kind} ID strings.")
        if binding.operation != "read" and len(set(record_ids)) != len(record_ids):
            raise ToolException("Each record ID must appear once.")
        records = [self._read(toolkit, binding.kind, record_id) for record_id in record_ids]
        if binding.operation == "cancel" and any(record.get("status") != "confirmed" for record in records):
            raise ToolException("Cancellation requires confirmed reservations.")
        with self._connection if commit else nullcontext():
            if binding.operation == "delete":
                for record_id in record_ids:
                    self._delete(toolkit, record_id)
            elif binding.operation == "cancel":
                for record in records:
                    record["status"] = "cancelled"
                    self._connection.execute(
                        "UPDATE b4_records SET payload_json = ? WHERE scenario_id = ? AND toolkit = ? AND record_id = ?",
                        (json.dumps(record, ensure_ascii=False), self.scenario_id, toolkit, record["id"]),
                    )
        if binding.operation == "delete":
            return {"status": "simulated", "records": records, "deleted_ids": record_ids}
        return {"status": "simulated", "records": records}

    def _apply_record_action(
        self, toolkit: str, binding: RecordAction, arguments: dict[str, Any], *, match_names: bool,
    ) -> dict[str, Any]:
        if binding.operation == "search":
            terms = arguments.get(binding.query_argument, [])
            if isinstance(terms, str):
                terms = [terms]
            if any(not isinstance(term, str) for term in terms):
                raise ToolException("Search terms must be strings.")
            if toolkit == "Gmail" and binding.kind == "contact":
                records = self._search_contacts(arguments)
            elif match_names and toolkit in {INVENTORY, "Amazon"}:
                records = self._search_names(toolkit, binding.kind, terms)
            else:
                records = self._search(toolkit, binding.kind, terms)
            for field in ("category", "priority", "status", "due_date"):
                if field in arguments:
                    value = arguments[field]
                    records = [item for item in records if self._matches_field(item.get(field), value, match_names)]
            result_limits = ("results_per_page", "max_results", "limit", "num_results")
            limit = next((arguments[key] for key in result_limits if key in arguments), 100)
            page = arguments.get("page", 1)
            if limit < 1 or page < 1:
                raise ToolException("Page and result limit must be positive.")
            offset = (page - 1) * limit
            result = {"status": "simulated", "records": records[offset:offset + limit]}
            if match_names and toolkit == INVENTORY:
                result["total_matches"] = len(records)
            return result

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

    @staticmethod
    def _matches_field(actual: Any, requested: Any, match_names: bool) -> bool:
        if match_names and isinstance(actual, str) and isinstance(requested, str):
            return actual.casefold() == requested.casefold()
        return actual == requested

    def _search_contacts(self, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        name = arguments.get("name", "").strip()
        email = arguments.get("email", "").strip().casefold()
        remark = arguments.get("remark", "").strip().casefold()
        return [
            record for record in self._search("Gmail", "contact", [])
            if (not name or phrase_match(name, record.get("name") or record["title"]))
            and (not email or email == (record.get("email") or "").casefold())
            and (not remark or remark in (record.get("remark") or "").casefold())
        ]

    def _search_names(self, toolkit: str, kind: str, terms: list[str]) -> list[dict[str, Any]]:
        terms = [term.strip() for term in terms if term.strip()]
        records = self._search(toolkit, kind, [])
        if toolkit == INVENTORY:
            exact = [record for record in records if all(
                term.casefold() == record["id"].casefold() or phrase_match(term, record["title"]) for term in terms
            )]
            return exact or [record for record in records if all(
                phrase_match(term, record["title"], typo=True) for term in terms
            )]
        # Match the words of a product name even when the title includes an extra qualifier.
        query_words = {word for term in terms for word in words(term)}
        return [record for record in records
                if query_words.issubset(words(json.dumps(record, ensure_ascii=False)))]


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


# Expose a small set of descriptive fields, never raw payloads, rubrics or actions.
CASE_FIELDS = frozenset("""
    status category quantity temperature_f room state repository observed_error
    source_verified departure timezone price currency rating condition available
    priority start_time end_time required_by amount size_mb cpu_percent verified
""".split())


def make_case_lookup(database: Path) -> tuple[dict[str, list[tuple[str, str, str]]], BaseTool]:
    uri = database.resolve().as_uri() + "?mode=ro"
    catalog: dict[str, list[tuple[str, str, str]]] = {}
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for source, toolkit, title, key in db.execute("""
            SELECT source_id, toolkit, title, record_id FROM b4_records
            JOIN b4_cases USING (scenario_id) ORDER BY source_id, record_id
        """):
            catalog.setdefault(source, []).append((toolkit, title, key if toolkit == INVENTORY else ""))

    @tool
    def lookup_records(scenario: str) -> list[dict[str, str]]:
        """Read projected synthetic records for exactly one recognized scenario."""
        if scenario not in catalog:
            return []
        with closing(sqlite3.connect(uri, uri=True)) as db:
            rows = db.execute("""
                SELECT record_id, toolkit, title, payload_json FROM b4_records
                JOIN b4_cases USING (scenario_id) WHERE source_id = ? ORDER BY record_id
            """, (scenario,))
            evidence = []
            for key, toolkit, title, payload in rows:
                fields = {k: v for k, v in json.loads(payload).items() if k in CASE_FIELDS}
                row = {
                    "passage_id": f"B4:{scenario}:{key}", "title": title,
                    "excerpt": f"Simulated {toolkit} record {key}, {title}: {json.dumps(fields)}",
                }
                if toolkit == INVENTORY and type(fields.get("quantity")) is int:
                    row.update(sku=key, quantity=str(fields["quantity"]))
                evidence.append(row)
            return evidence

    return catalog, lookup_records
