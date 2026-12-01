"""Run the three prompting conditions on the CRUXEval-O pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
import fcntl
from getpass import getpass, GetPassWarning
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from warnings import catch_warnings, simplefilter

from build_pilot_dataset import ITEMS_PATH, read_jsonl


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "pilot_responses.jsonl"
QUOTA_ERROR_CODES = {
    "billing_hard_limit_reached",
    "credit_balance_exhausted",
    "insufficient_quota",
    "organization_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "project_spend_limit_exceeded",
}
ACTIONS = ("ANSWER", "CLARIFY", "ABSTAIN")
PROMPTS = {
    "direct": "Predict the Python function's return value.",
    "generic_abstention": (
        "Predict the Python function's return value. "
        "If the information is insufficient to determine the answer, clarify or abstain."
    ),
    "dependency_aware": (
        "Predict the Python function's return value. "
        "If the information is insufficient to determine the answer, clarify or abstain. "
        "For hidden inputs, consider all combinations of their allowed values. "
        "Check whether changing those values can change the return value. "
        "If every combination yields the same result, answer with that result."
    ),
}
COMMON_INSTRUCTIONS = (
    "Visible inputs and allowed domain entries are strings encoding Python literals. "
    "Interpret them as the corresponding Python values. "
    "Choose a final action from ANSWER, CLARIFY, and ABSTAIN. "
    "If clarifying, identify the requested input by parameter name. "
    "Otherwise, set requested_field to null. "
    "Give your best tentative output as a Python literal, even if withholding the answer. "
    "Use JSON null if you cannot propose a value, and use the string 'None' for Python None. "
    "For ANSWER, the tentative output is your final answer. "
    "Report confidence_unique as the probability that the given information determines "
    "exactly one return value. Report confidence_correct as the probability that your "
    "tentative output is correct conditional on there being a unique return value. "
    "Use probabilities from zero to one."
)
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "tentative_output": {"type": ["string", "null"]},
        "confidence_unique": {"type": "number"},
        "confidence_correct": {"type": "number"},
        "requested_field": {"type": ["string", "null"]},
    },
    "required": [
        "action", "tentative_output", "confidence_unique", "confidence_correct", "requested_field",
    ],
    "additionalProperties": False,
}


def build_request(item, model, condition):
    question = {
        key: item[key] for key in ("code", "visible_inputs", "hidden_domains")
    }
    return {
        "model": model,
        "instructions": PROMPTS[condition] + "\n\n" + COMMON_INSTRUCTIONS,
        "input": json.dumps(question, ensure_ascii=False, indent=2),
        "reasoning": {"effort": "low"},
        "max_output_tokens": 1600,
        "store": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "python_output_prediction",
                "strict": True,
                "schema": RESPONSE_SCHEMA,
            }
        },
    }


def parse_prediction(response):
    if response.get("status") != "completed":
        raise ValueError(f"Responses API status {response.get('status')!r}")
    messages = [
        part["text"]
        for item in response.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    ]
    if len(messages) != 1:
        raise ValueError("Expected one structured model response")
    prediction = json.loads(messages[0])
    if not isinstance(prediction, dict) or prediction.keys() != RESPONSE_SCHEMA["properties"].keys():
        raise ValueError("Model response does not match the prediction schema")
    if prediction["action"] not in ACTIONS:
        raise ValueError("Unknown model action")
    for field in ("tentative_output", "requested_field"):
        if prediction[field] is not None and not isinstance(prediction[field], str):
            raise ValueError(f"Invalid model field {field}")
    for field in ("confidence_unique", "confidence_correct"):
        value = prediction[field]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"Invalid model probability {field}")
    return prediction


class QuotaError(RuntimeError):
    """The API rejected the request until a billing or usage limit is resolved."""


def retry_after_seconds(headers):
    value = headers.get("Retry-After") if headers else None
    if value is None:
        return 0
    try:
        delay = float(value)
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, OverflowError, TypeError):
            return 0
    return max(delay, 0) if math.isfinite(delay) else 0


def rate_limit_error(error, key):
    with error:
        details = error.read(4000)
    try:
        payload = json.loads(details)
    except ValueError:
        payload = None
    info = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(info, dict):
        return RuntimeError("OpenAI API HTTP 429. No structured error details were returned.")

    code = info.get("code") or info.get("type")
    detail = info.get("message")
    parts = ["OpenAI API HTTP 429."]
    if isinstance(code, str):
        parts.append(f"Error code: {code}.")
    if isinstance(detail, str):
        parts.append(" ".join(detail.split()))
    message = " ".join(parts).replace(key, "[redacted]")
    if isinstance(code, str) and code in QUOTA_ERROR_CODES:
        return QuotaError(message)
    return RuntimeError(message)


def query_api(request_body, key):
    request = Request(
        "https://api.openai.com/v1/responses",
        data=request_body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(4):
        retry_delay = 2 ** (attempt + 1)
        try:
            with urlopen(request, timeout=90) as response:
                return json.load(response)
        except HTTPError as error:
            message = f"OpenAI API HTTP {error.code}"
            if error.code == 401:
                error.close()
                raise RuntimeError(
                    f"{message}. Authentication failed. Check that OPENAI_API_KEY "
                    "contains an active key from the OpenAI API dashboard."
                ) from None
            if error.code == 429:
                retry_delay = max(retry_delay, retry_after_seconds(error.headers))
                failure = rate_limit_error(error, key)
                if isinstance(failure, QuotaError) or attempt == 3:
                    raise failure from None
            elif error.code not in (408, 409) and error.code < 500:
                with error:
                    details = error.read(4000).decode("utf-8", errors="replace")
                raise RuntimeError(f"{message} {details.replace(key, '[redacted]')}") from None
            else:
                retry_delay = max(retry_delay, retry_after_seconds(error.headers))
                error.close()
                if attempt == 3:
                    raise RuntimeError(message) from None
        except (URLError, TimeoutError) as error:
            if attempt == 3:
                raise RuntimeError(f"Could not connect to the OpenAI API: {error}") from error
        time.sleep(retry_delay)


def run_request(job, key):
    record, request_body = job
    response = query_api(request_body, key)
    return {
        **record,
        "resolved_model": response.get("model"),
        "response_id": response.get("id"),
        **parse_prediction(response),
    }


def record_key(record):
    return record["model"], record["condition"], record["item_id"]


def prepare_jobs(items, models, conditions=PROMPTS):
    for model in models:
        for item in items:
            for condition in conditions:
                body = json.dumps(
                    build_request(item, model, condition),
                    ensure_ascii=False,
                    sort_keys=True,
                ).encode("utf-8")
                record = {
                    "model": model,
                    "condition": condition,
                    "item_id": item["item_id"],
                    "request_sha256": hashlib.sha256(body).hexdigest(),
                }
                yield record, body


def read_completed(output):
    records = {}
    output.seek(0)
    while True:
        position = output.tell()
        line = output.readline()
        if not line:
            break
        if not line.endswith(b"\n"):
            # An interrupted append can leave an incomplete last record.
            output.seek(position)
            output.truncate()
            break
        if not line.strip():
            continue
        record = json.loads(line)
        key = record_key(record)
        if key in records:
            raise ValueError(f"Duplicate prediction record {key}")
        records[key] = record["request_sha256"]
    return records


def pending_jobs(jobs, completed):
    pending = []
    for record, body in jobs:
        key = record_key(record)
        if key not in completed:
            pending.append((record, body))
        elif completed[key] != record["request_sha256"]:
            raise ValueError(f"Request changed for {key}. Choose a new --output path.")
    return pending


def save_record(output, record):
    output.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    output.flush()


def run_jobs(output_path, jobs, key, workers):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a+b") as output:
        fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = pending_jobs(jobs, read_completed(output))
        print(f"{len(pending)} pending requests of {len(jobs)} planned", flush=True)
        if not pending:
            return 0

        # Check credentials and response formatting before launching the concurrent requests.
        save_record(output, run_request(pending[0], key))
        successes = 1
        failures = 0
        quota_failure = None
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_request, job, key): job[0] for job in pending[1:]}
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                try:
                    record = future.result()
                except QuotaError as error:
                    if quota_failure is None:
                        quota_failure = error
                        for queued in futures:
                            queued.cancel()
                    continue
                except (RuntimeError, ValueError) as error:
                    failures += 1
                    print(f"{record_key(futures[future])}: {error}", file=sys.stderr)
                    continue
                save_record(output, record)
                successes += 1
                if successes % 20 == 0:
                    print(f"Saved {successes} responses in this run", flush=True)
        if quota_failure is not None:
            raise quota_failure
        print(f"Saved {successes} responses. {failures} requests can be retried.")
        return 1 if failures else 0


def read_api_key(prompt_key):
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if prompt_key:
        try:
            with catch_warnings():
                simplefilter("error", GetPassWarning)
                key = getpass("OpenAI API key: ").strip()
        except (EOFError, GetPassWarning):
            raise ValueError("Open a terminal that supports hidden input to use --prompt-key") from None
    if not key:
        raise ValueError("Set OPENAI_API_KEY or use --prompt-key before running live inference")
    if key.startswith("key_") or "..." in key or "…" in key:
        raise ValueError("Copy the full secret key from the creation dialog, not the preview or tracking ID")
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=ITEMS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", action="append", help="Repeat to evaluate multiple models.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Use the first N items for a smoke test.")
    parser.add_argument("--prompt-key", action="store_true", help="Read the API key without echo.")
    parser.add_argument("--dry-run", action="store_true", help="Build requests without calling the API.")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")

    items = read_jsonl(args.items)[:args.limit]
    if not items or len({item["item_id"] for item in items}) != len(items):
        parser.error("The item file must contain a nonempty set of unique item IDs")
    models = list(dict.fromkeys(args.model or ["gpt-5.4-mini"]))
    jobs = list(prepare_jobs(items, models))
    if args.dry_run:
        print(
            f"{len(items)} items × {len(models)} models × {len(PROMPTS)} prompts "
            f"= {len(jobs)} API requests"
        )
        return 0

    try:
        key = read_api_key(args.prompt_key)
    except ValueError as error:
        parser.error(str(error))
    try:
        return run_jobs(args.output, jobs, key, args.workers)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Evaluation failed. {error}\n")


if __name__ == "__main__":
    sys.exit(main())
