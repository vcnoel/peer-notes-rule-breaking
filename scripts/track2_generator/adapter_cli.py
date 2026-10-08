"""File-only interface; prints IDs/paths/status, never prompt/response content."""
import argparse
import json
from pathlib import Path

from generator_adapter import export_request, import_response, load, record_validation, release_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export")
    export.add_argument("--row", required=True)
    export.add_argument("--local-repo", required=True)
    export.add_argument("--private-root", required=True)
    export.add_argument("--config", required=True, help="Private JSON kwargs for export_request")
    imp = sub.add_parser("import-response")
    imp.add_argument("--request", required=True)
    imp.add_argument("--request-sha256", required=True)
    imp.add_argument("--raw-response", required=True)
    imp.add_argument("--receipt", required=True)
    validate = sub.add_parser("record-validation")
    validate.add_argument("--task-dir", required=True)
    validate.add_argument("--receipt", required=True)
    summary = sub.add_parser("release-summary")
    summary.add_argument("--private-root", required=True)
    args = parser.parse_args()
    if args.action == "export":
        path = export_request(load(args.row), args.local_repo, args.private_root, **load(args.config))
        print(json.dumps({"request_path": str(path), "request_sha256": load(path)["request_sha256"]}))
    elif args.action == "import-response":
        result = import_response(args.request, expected_request_sha256=args.request_sha256,
                                 raw_response=Path(args.raw_response).read_text(), receipt=load(args.receipt))
        print(json.dumps({key: result[key] for key in ("task_id", "status", "candidate_sha256")}))
    elif args.action == "record-validation":
        result = record_validation(args.task_dir, load(args.receipt))
        print(json.dumps({key: result[key] for key in ("task_id", "status")}))
    else:
        print(json.dumps(release_summary(args.private_root), indent=2))


if __name__ == "__main__":
    main()
