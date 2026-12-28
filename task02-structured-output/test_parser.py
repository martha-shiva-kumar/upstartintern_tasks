import json
import unittest

from pydantic import ValidationError

from parser import (
    DEMO_CASES,
    DemoModel,
    OperationsTicket,
    extract_ticket,
    parse_and_validate,
)


class StructuredOutputTests(unittest.TestCase):
    def test_rejects_markdown_fenced_json(self) -> None:
        raw = '```json\n{"order_id": null, "location": null, "issue_category": "delay", "urgency": "low", "action_required": "Notify client"}\n```'
        with self.assertRaises(json.JSONDecodeError):
            parse_and_validate(raw)

    def test_rejects_extra_hallucinated_key(self) -> None:
        raw = (
            '{"order_id": "ORD-8841", "location": "Hyderabad hub", '
            '"issue_category": "delay", "urgency": "high", '
            '"action_required": "Send ETA", "status": "Pending"}'
        )
        with self.assertRaises(ValidationError):
            parse_and_validate(raw)

    def test_rejects_placeholder_string(self) -> None:
        raw = (
            '{"order_id": "Unknown", "location": null, '
            '"issue_category": "damage", "urgency": "high", '
            '"action_required": "Inspect crate"}'
        )
        with self.assertRaises(ValidationError):
            parse_and_validate(raw)

    def test_rejects_invalid_order_id_format(self) -> None:
        raw = (
            '{"order_id": "#ORD-9012", "location": null, '
            '"issue_category": "inventory", "urgency": "medium", '
            '"action_required": "Check stock"}'
        )
        with self.assertRaises(ValidationError):
            parse_and_validate(raw)

    def test_rejects_invalid_enum(self) -> None:
        raw = (
            '{"order_id": null, "location": null, '
            '"issue_category": "Damaged crate", "urgency": "High", '
            '"action_required": "Inspect crate"}'
        )
        with self.assertRaises(ValidationError):
            parse_and_validate(raw)

    def test_retry_loop_repairs_bad_output(self) -> None:
        _, message, scripted = DEMO_CASES[0]
        model = DemoModel(scripted)
        ticket = extract_ticket(message, model, max_retries=3, verbose=False)
        self.assertIsInstance(ticket, OperationsTicket)
        self.assertEqual(model.calls, 3)
        self.assertEqual(ticket.order_id, "ORD-8841")
        self.assertEqual(ticket.issue_category, "delay")

    def test_deterministic_fence_repair_recovers(self) -> None:
        valid = (
            '{"order_id": "ORD-1234", "location": null, '
            '"issue_category": "delay", "urgency": "low", '
            '"action_required": "Notify customer of ETA"}'
        )
        fenced = f"Here is your JSON:\n```json\n{valid}\n```"
        ticket = extract_ticket(
            "test", DemoModel([fenced]), max_retries=2, verbose=False
        )
        self.assertIsInstance(ticket, OperationsTicket)
        self.assertEqual(ticket.order_id, "ORD-1234")

    def test_exhausted_retries_raise_error(self) -> None:
        with self.assertRaises(RuntimeError):
            extract_ticket(
                "test",
                DemoModel(["not valid json"]),
                max_retries=2,
                verbose=False,
            )


if __name__ == "__main__":
    unittest.main()
