"""Checks for the parts that cannot run in the build sandbox (FastAPI, Streamlit, Docker, Render, Postgres):
they are compiled / parsed / cross-checked against the code, which catches typos and drift, not runtime behaviour."""
import ast
import py_compile
import re
from pathlib import Path

import pytest
import yaml

from evalops.config import Settings
from evalops.store.schema import TABLE_NAMES, postgres_migration

ROOT = Path(__file__).resolve().parent.parent


def test_every_python_file_compiles():
    files = list((ROOT / "src").rglob("*.py")) + list((ROOT / "dashboard").rglob("*.py")) + list((ROOT / "tests").rglob("*.py"))
    assert len(files) > 25
    for f in files:
        py_compile.compile(str(f), doraise=True)


def test_committed_migration_is_exactly_what_the_code_generates():
    assert (ROOT / "supabase/migrations/001_init.sql").read_text() == postgres_migration() + "\n"


def api_routes():
    tree = ast.parse((ROOT / "src/evalops/api.py").read_text())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                        and isinstance(dec.func.value, ast.Name) and dec.func.value.id == "app"
                        and dec.func.attr in ("get", "post", "delete") and dec.args):
                    deps = [ast.unparse(d) for d in node.args.defaults + node.args.kw_defaults if d is not None]
                    out.append((dec.func.attr.upper(), dec.args[0].value, "\n".join(deps), node.args))
    return out


def test_every_api_route_requires_authentication_except_health_and_metrics():
    public = {"/healthz", "/readyz", "/metrics"}
    routes = api_routes()
    assert len(routes) >= 25
    for method, path, deps, _ in routes:
        if path in public:
            continue
        assert "Depends(admin)" in deps or "Depends(principal)" in deps, f"{method} {path} has no auth dependency"


def test_destructive_and_data_reading_routes_need_admin_not_just_an_ingest_key():
    must_be_admin = {("GET", "/v1/traces"), ("GET", "/v1/traces/{trace_id}"), ("POST", "/v1/datasets"),
                     ("POST", "/v1/eval-runs"), ("POST", "/v1/keys"), ("DELETE", "/v1/keys/{key_id}"),
                     ("POST", "/v1/labels"), ("GET", "/v1/alerts"), ("GET", "/v1/overview")}
    seen = {(m, p): d for m, p, d, _ in api_routes()}
    for key in must_be_admin:
        assert "Depends(admin)" in seen[key], key
    assert "Depends(principal)" in seen[("POST", "/v1/ingest")]          # an ingest key may send traces


def test_the_documented_endpoints_exist():
    paths = {(m, p) for m, p, _, _ in api_routes()}
    for needed in (("POST", "/v1/ingest"), ("GET", "/healthz"), ("GET", "/readyz"), ("POST", "/v1/eval-runs"),
                   ("GET", "/v1/eval-runs/{run_id}/compare/{baseline_id}"), ("GET", "/metrics")):
        assert needed in paths


def load(name):
    return yaml.safe_load((ROOT / name).read_text())


def test_render_blueprint_is_consistent_with_the_repository():
    bp = load("render.yaml")
    names = {s["name"] for s in bp["services"]}
    assert names == {"evalops-api", "evalops-dashboard"}
    for s in bp["services"]:
        assert s["runtime"] == "docker" and s["plan"] == "free" and s["healthCheckPath"].startswith("/")
        assert (ROOT / s["dockerfilePath"]).exists() and s["autoDeployTrigger"] == "commit"
    api = next(s for s in bp["services"] if s["name"] == "evalops-api")
    env = {e["key"]: e for e in api["envVars"]}
    for secret in ("EVALOPS_DATABASE_URL", "EVALOPS_BOOTSTRAP_ADMIN_KEY", "GEMINI_API_KEY"):
        assert env[secret].get("sync") is False and "value" not in env[secret], f"{secret} must not be hardcoded"
    assert env["EVALOPS_INLINE_WORKER"]["value"] == "true"              # free plan has no background workers
    assert env["EVALOPS_METRICS_TOKEN"].get("generateValue") is True


def known_settings():
    return {"EVALOPS_" + f.upper() for f in Settings.model_fields}


def test_every_evalops_variable_in_deploy_files_is_a_real_setting():
    allowed_extra = {"EVALOPS_API_URL", "EVALOPS_BOOTSTRAP_ADMIN_KEY"}       # the dashboard's own variable
    texts = [(ROOT / n).read_text() for n in ("render.yaml", "docker-compose.yml", ".env.example")]
    used = set(re.findall(r"EVALOPS_[A-Z_]+", "\n".join(texts)))
    unknown = used - known_settings() - allowed_extra
    assert not unknown, f"unknown settings (typo, or a setting that does not exist): {unknown}"


def test_dockerfile_basics():
    text = (ROOT / "Dockerfile").read_text()
    assert re.search(r"^FROM python:3\.\d+-slim$", text, re.M)
    assert "USER app" in text and "useradd" in text                      # not root
    assert "pip install" in text and "[serve,ui,gemini]" in text
    ignore = (ROOT / ".dockerignore").read_text().split()
    assert ".env" in ignore and ".git" in ignore


def test_compose_has_database_with_healthcheck_and_no_inline_secrets():
    c = load("docker-compose.yml")
    assert set(c["services"]) == {"db", "api", "dashboard"}
    assert "healthcheck" in c["services"]["db"]
    assert c["services"]["api"]["depends_on"]["db"]["condition"] == "service_healthy"
    raw = (ROOT / "docker-compose.yml").read_text()
    assert ":?" in raw                                                   # required variables fail loudly when missing


def test_env_example_has_no_real_secrets_and_gitignore_protects_dotenv():
    for line in (ROOT / ".env.example").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            key, _, value = line.partition("=")
            assert not re.search(r"(?i)(aiza|sk-|ek_[A-Za-z0-9_-]{20,})", value), key
    assert ".env" in (ROOT / ".gitignore").read_text().split()


def test_ci_workflow_runs_tests_then_the_gate():
    ci = load(".github/workflows/ci.yml")
    assert set(ci["jobs"]) == {"test", "eval-gate"} and ci["jobs"]["eval-gate"]["needs"] == "test"
    gate_steps = " ".join(str(s.get("run", "")) for s in ci["jobs"]["eval-gate"]["steps"])
    assert "evalops ci" in gate_steps and "eval/baseline.json" in gate_steps


def test_every_table_has_row_level_security_and_the_api_roles_lose_their_grants():
    sql = (ROOT / "supabase/migrations/001_init.sql").read_text()
    for t in TABLE_NAMES:
        assert f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY;" in sql
    assert "REVOKE ALL ON ALL TABLES IN SCHEMA public FROM anon, authenticated" in sql
    assert "IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon')" in sql          # skipped on plain Postgres


def test_postgres_statements_never_contain_question_marks_or_percent_signs():
    # qmark_to_format() rewrites '?' and '%'; schema statements are sent through the same path
    from evalops.store.schema import postgres_statements
    for stmt in postgres_statements():
        assert "?" not in stmt and "%" not in stmt


def test_pyproject_declares_the_entry_point_and_extras():
    text = (ROOT / "pyproject.toml").read_text()
    assert 'evalops = "evalops.cli:main"' in text
    for extra in ("serve", "ui", "gemini", "dev"):
        assert re.search(rf"^{extra} = \[", text, re.M), extra
