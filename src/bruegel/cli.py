from __future__ import annotations

import argparse
import ipaddress
import os
import subprocess
import sys
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlsplit

RESTART_CHILD_ENV = "BRUEGEL_RESTART_CHILD"
RESTART_GENERATION_ENV = "BRUEGEL_RESTART_GENERATION"
RESTART_EXIT_CODE = 75


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bruegel")
    commands = parser.add_subparsers(dest="command", required=True)
    annotations = commands.add_parser("annotations", help="Browser annotation application")
    annotation_commands = annotations.add_subparsers(dest="annotations_command", required=True)
    serve = annotation_commands.add_parser("serve", help="Discover and serve annotation projects")
    serve.add_argument("roots", metavar="ROOT", nargs="+", type=Path)
    serve.add_argument("--project", metavar="ID")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--no-open", action="store_true")
    serve.add_argument("--allow-non-loopback", action="store_true")
    serve.add_argument("--allowed-host", action="append", default=[])
    serve.add_argument("--external-origin")
    serve.add_argument("--proxy-prefix", default="")
    serve.add_argument("--no-restart", action="store_true")
    serve.add_argument(
        "--direct-only",
        action="store_true",
        help="Serve stateless direct views without discovering annotation projects",
    )
    normalize = annotation_commands.add_parser(
        "normalize",
        help="Clip saved polygons inside their project and make same-kind shapes disjoint",
    )
    normalize.add_argument("roots", metavar="ROOT", nargs="+", type=Path)
    normalize.add_argument(
        "--project",
        metavar="ID",
        action="append",
        default=[],
        help="Normalize only this project (repeatable); all discovered projects otherwise",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_arguments = list(argv) if argv is not None else sys.argv[1:]
    arguments = build_parser().parse_args(raw_arguments)
    if arguments.command == "annotations" and arguments.annotations_command == "serve":
        if not arguments.no_restart and os.environ.get(RESTART_CHILD_ENV) != "1":
            return _restart_loop(raw_arguments)
        return _serve_annotations(arguments)
    if arguments.command == "annotations" and arguments.annotations_command == "normalize":
        return _normalize_annotations(arguments)
    raise AssertionError("unreachable command")


def _serve_annotations(arguments: argparse.Namespace) -> int:
    if not 1 <= arguments.port <= 65535:
        raise SystemExit("--port must be between 1 and 65535")
    try:
        loopback = ipaddress.ip_address(arguments.host).is_loopback
    except ValueError:
        loopback = arguments.host.lower() == "localhost"
    if not loopback and not arguments.allow_non_loopback:
        raise SystemExit(
            "refusing a non-loopback bind; pass --allow-non-loopback only behind an "
            "authenticated deployment boundary"
        )
    if not loopback and not arguments.allowed_host:
        raise SystemExit("non-loopback binds require at least one --allowed-host")

    try:
        import uvicorn
    except ImportError as error:
        raise SystemExit("Install Bruegel's web dependencies to serve annotations") from error

    from .annotation_projects import ManifestError, ProjectCatalog, discover_annotation_projects
    from .annotation_server import create_annotation_app

    try:
        catalog = (
            ProjectCatalog([])
            if arguments.direct_only
            else discover_annotation_projects(arguments.roots)
        )
    except ManifestError as error:
        raise SystemExit(str(error)) from error
    if arguments.project is not None:
        if arguments.direct_only:
            raise SystemExit("--project cannot be combined with --direct-only")
        try:
            catalog.get(arguments.project)
        except KeyError as error:
            raise SystemExit(f"unknown annotation project: {arguments.project}") from error

    allowed_hosts = list(arguments.allowed_host)
    if loopback:
        allowed_hosts.extend(["127.0.0.1", "localhost", "[::1]"])
    if arguments.external_origin:
        external_host = urlsplit(arguments.external_origin).hostname
        if external_host:
            allowed_hosts.append(external_host)
    restart_callback = None
    if not arguments.no_restart:

        def restart_callback() -> None:
            threading.Timer(0.2, os._exit, args=(RESTART_EXIT_CODE,)).start()

    app = create_annotation_app(
        catalog=catalog,
        allowed_hosts=sorted(set(allowed_hosts)),
        external_origin=arguments.external_origin,
        restart_callback=restart_callback,
        proxy_prefix=arguments.proxy_prefix,
        view_roots=arguments.roots,
    )
    if not arguments.no_open and os.environ.get(RESTART_GENERATION_ENV, "1") == "1":
        browser_host = {
            "0.0.0.0": "127.0.0.1",
            "::": "::1",
        }.get(arguments.host, arguments.host)
        if ":" in browser_host:
            browser_host = f"[{browser_host}]"
        suffix = f"annotations/{arguments.project}/" if arguments.project else "annotations/"
        url = f"http://{browser_host}:{arguments.port}/{suffix}"
        threading.Timer(0.75, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=arguments.host, port=arguments.port)
    return 0


def _normalize_annotations(arguments: argparse.Namespace) -> int:
    from .annotation_projects import ManifestError, discover_annotation_projects
    from .annotation_server import normalize_project_annotation_files

    try:
        catalog = discover_annotation_projects(arguments.roots)
        projects = (
            [catalog.get(project_id) for project_id in arguments.project]
            if arguments.project
            else list(catalog)
        )
    except ManifestError as error:
        raise SystemExit(str(error)) from error
    except KeyError as error:
        raise SystemExit(f"unknown annotation project: {error.args[0]}") from error
    for project in projects:
        for result in normalize_project_annotation_files(project):
            print(
                f"{result['project_id']} {result['group_id']} {result['path']}: "
                f"{result['changed_feature_count']} features changed"
            )
    return 0


def _restart_loop(arguments: list[str]) -> int:
    generation = 0
    while True:
        generation += 1
        environment = dict(os.environ)
        environment[RESTART_CHILD_ENV] = "1"
        environment[RESTART_GENERATION_ENV] = str(generation)
        child = subprocess.run(
            [sys.executable, "-m", "bruegel.cli", *arguments],
            env=environment,
            check=False,
        )
        if child.returncode != RESTART_EXIT_CODE:
            return child.returncode
        print("Restarting Bruegel annotation server...", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
