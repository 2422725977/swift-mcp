"""10 Deterministic In-Memory Mock MCP Servers and the 360-Case Bilingual Execution Suite (`SwiftMCP-Live-MCP-360`)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

from swiftmcp.schema import RouterDecision, ToolCallItem
from swiftmcp.tool_normalizer import normalize_tool_list

CategoryType = Literal[
    "high_noise_exec",
    "contrastive_complete",
    "contrastive_optional",
    "clarify_missing",
    "namespace_trap",
    "direct_reply",
    "post_tool_stop",
]


@dataclass(slots=True)
class LiveMCPBenchCase:
    case_id: str
    domain: str
    lang: Literal["en", "zh"]
    category: CategoryType
    tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    gold_decision: RouterDecision


def _prop(t: str, desc: str, **extra: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"type": t, "description": desc}
    d.update(extra)
    return d


def _tool(name: str, desc: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "name": name,
        "description": desc,
        "inputSchema": {
            "type": "object",
            "properties": props,
            "required": required,
        },
    }


def build_mock_mcp_catalog() -> dict[str, list[dict[str, Any]]]:
    return {
        "filesystem": [
            _tool("filesystem__read_file", "Read UTF-8 file contents from workspace", {"path": _prop("string", "Relative file path"), "encoding": _prop("string", "Text encoding", enum=["utf-8", "ascii"], default="utf-8")}, ["path"]),
            _tool("filesystem__write_file", "Write text content to a workspace file", {"path": _prop("string", "Relative file path"), "content": _prop("string", "File text"), "overwrite": _prop("boolean", "Overwrite existing", default=True)}, ["path", "content"]),
            _tool("filesystem__list_dir", "List files in a directory", {"dir_path": _prop("string", "Directory path", default="."), "recursive": _prop("boolean", "Recurse subdirectories", default=False)}, []),
            _tool("filesystem__delete_file", "Delete a single file from workspace", {"path": _prop("string", "File path to delete"), "force": _prop("boolean", "Force delete", default=False)}, ["path"]),
        ],
        "github": [
            _tool("github__list_pulls", "List GitHub pull requests in a repository", {"owner": _prop("string", "GitHub org/user"), "repo": _prop("string", "Repository name"), "state": _prop("string", "PR state", enum=["open", "closed", "all"], default="open"), "limit": _prop("integer", "Max items", minimum=1, maximum=100, default=20)}, ["owner", "repo"]),
            _tool("github__create_issue", "Create a new issue in a GitHub repository", {"owner": _prop("string", "GitHub org"), "repo": _prop("string", "Repo name"), "title": _prop("string", "Issue title"), "priority": _prop("string", "Priority label", enum=["low", "medium", "high"], default="medium")}, ["owner", "repo", "title"]),
            _tool("github__get_commit", "Fetch metadata for a Git commit SHA", {"owner": _prop("string", "GitHub org"), "repo": _prop("string", "Repo name"), "sha": _prop("string", "Commit hash")}, ["owner", "repo", "sha"]),
            _tool("gitlab__create_issue", "Create an issue in a self-hosted GitLab project", {"project_slug": _prop("string", "GitLab group/project slug"), "title": _prop("string", "Issue title"), "confidential": _prop("boolean", "Confidential flag", default=False)}, ["project_slug", "title"]),
        ],
        "postgres": [
            _tool("postgres__describe_table", "Inspect column definitions of a PostgreSQL table", {"schema_name": _prop("string", "DB schema", default="public"), "table_name": _prop("string", "Table name")}, ["table_name"]),
            _tool("postgres__count_rows", "Count rows in a PostgreSQL table with optional status filter", {"table_name": _prop("string", "Table name"), "status_filter": _prop("string", "Optional status value", enum=["active", "pending", "archived", "all"], default="all")}, ["table_name"]),
            _tool("postgres__run_select", "Execute a read-only named analytics query", {"view_name": _prop("string", "Registered view"), "limit": _prop("integer", "Row cap", minimum=1, maximum=500, default=50)}, ["view_name"]),
            _tool("postgres__list_schemas", "List database schemas in the connected cluster", {"include_system": _prop("boolean", "Include pg_catalog", default=False)}, []),
        ],
        "docker_k8s": [
            _tool("docker__list_containers", "List local Docker containers", {"status": _prop("string", "Container status", enum=["running", "exited", "all"], default="running")}, []),
            _tool("docker__restart_container", "Restart a Docker container by ID or name", {"container_id": _prop("string", "Container ID or name"), "timeout_sec": _prop("integer", "Stop timeout seconds", minimum=1, maximum=120, default=10)}, ["container_id"]),
            _tool("docker__remove_container", "Remove a stopped Docker container", {"container_id": _prop("string", "Container ID or name"), "force": _prop("boolean", "Force kill running container", default=False)}, ["container_id"]),
            _tool("k8s__delete_pod", "Delete a Kubernetes Pod in a cluster namespace", {"namespace": _prop("string", "K8s namespace"), "pod_name": _prop("string", "Pod name"), "force": _prop("boolean", "Grace period 0", default=False)}, ["namespace", "pod_name"]),
        ],
        "slack_mail": [
            _tool("slack__post_message", "Post a message to a Slack channel", {"channel": _prop("string", "Slack channel name without #"), "text": _prop("string", "Message text"), "notify_here": _prop("boolean", "Append @here", default=False)}, ["channel", "text"]),
            _tool("slack__list_channels", "List workspace Slack channels", {"visibility": _prop("string", "Channel visibility", enum=["public", "private", "all"], default="public")}, []),
            _tool("email__send_message", "Send an SMTP email message", {"recipient": _prop("string", "Recipient email address"), "subject": _prop("string", "Email subject"), "body": _prop("string", "Plain-text body")}, ["recipient", "subject", "body"]),
            _tool("email__search_inbox", "Search inbox messages by sender or keyword", {"query": _prop("string", "Search query"), "folder": _prop("string", "Mailbox folder", enum=["inbox", "sent", "archive"], default="inbox")}, ["query"]),
        ],
        "calendar": [
            _tool("calendar__list_events", "List calendar events for a date", {"date": _prop("string", "ISO date YYYY-MM-DD"), "timezone": _prop("string", "IANA timezone", default="Asia/Shanghai")}, ["date"]),
            _tool("calendar__create_event", "Schedule a calendar meeting", {"title": _prop("string", "Event title"), "start_iso": _prop("string", "Start ISO timestamp"), "duration_min": _prop("integer", "Duration minutes", minimum=5, maximum=480, default=30)}, ["title", "start_iso"]),
            _tool("tasks__create_todo", "Create a personal task item", {"title": _prop("string", "Task title"), "due_date": _prop("string", "Optional due date", default="none"), "priority": _prop("string", "Priority", enum=["p0", "p1", "p2"], default="p1")}, ["title"]),
            _tool("tasks__complete_todo", "Mark a task item completed", {"task_id": _prop("string", "Task identifier")}, ["task_id"]),
        ],
        "ecommerce_orders": [
            _tool("orders__get_order", "Fetch internal e-commerce order details", {"order_id": _prop("string", "Order ID e.g. ORD-xxx")}, ["order_id"]),
            _tool("orders__refund_order", "Issue an e-commerce store order refund", {"order_id": _prop("string", "Order ID"), "reason": _prop("string", "Refund reason", enum=["damaged", "late_delivery", "customer_cancel"]), "currency": _prop("string", "ISO currency", enum=["USD", "CNY", "EUR"], default="CNY")}, ["order_id", "reason"]),
            _tool("orders__list_recent", "List most recent store orders", {"limit": _prop("integer", "Max orders", minimum=1, maximum=100, default=10), "channel": _prop("string", "Sales channel", enum=["web", "app", "all"], default="all")}, []),
            _tool("stripe__create_refund", "Refund a Stripe payment charge ID directly", {"charge_id": _prop("string", "Stripe ch_xxx ID"), "amount_cents": _prop("integer", "Refund amount in cents", minimum=1)}, ["charge_id", "amount_cents"]),
        ],
        "crm": [
            _tool("crm__lookup_contact", "Lookup enterprise customer contact by company and name", {"company": _prop("string", "Company name"), "contact_name": _prop("string", "Contact full name")}, ["company", "contact_name"]),
            _tool("crm__update_deal_stage", "Move a CRM deal to a new pipeline stage", {"deal_id": _prop("string", "Deal identifier"), "stage": _prop("string", "Pipeline stage", enum=["qualified", "proposal", "won", "lost"])}, ["deal_id", "stage"]),
            _tool("jira__create_issue", "Create a Jira ticket under a project key", {"project_key": _prop("string", "Jira uppercase key e.g. OPS"), "summary": _prop("string", "Ticket summary"), "issue_type": _prop("string", "Jira type", enum=["Bug", "Task", "Story"], default="Bug")}, ["project_key", "summary"]),
            _tool("crm__list_tickets", "List customer support tickets", {"severity": _prop("string", "Ticket severity", enum=["sev1", "sev2", "sev3", "all"], default="all")}, []),
        ],
        "cloud_metrics": [
            _tool("metrics__query_cpu", "Query p95 CPU utilization for a service", {"service": _prop("string", "Service slug"), "window": _prop("string", "Time window", enum=["5m", "1h", "24h"], default="1h")}, ["service"]),
            _tool("metrics__list_alerts", "List active monitoring alerts", {"env": _prop("string", "Environment", enum=["prod", "staging", "dev"], default="prod")}, []),
            _tool("metrics__ack_alert", "Acknowledge an incident alert ID", {"alert_id": _prop("string", "Alert ID"), "comment": _prop("string", "Ack note", default="acknowledged")}, ["alert_id"]),
            _tool("metrics__get_service_slo", "Retrieve monthly SLO attainment for a service", {"service": _prop("string", "Service slug"), "month": _prop("string", "YYYY-MM month", default="2026-11")}, ["service"]),
        ],
        "web_fetch": [
            _tool("web__fetch_url", "Fetch clean markdown text from an HTTPS URL", {"url": _prop("string", "Target URL"), "timeout_sec": _prop("integer", "Request timeout", minimum=1, maximum=60, default=15)}, ["url"]),
            _tool("web__search_docs", "Search internal developer documentation", {"keyword": _prop("string", "Search phrase"), "top_k": _prop("integer", "Result count", minimum=1, maximum=20, default=5)}, ["keyword"]),
            _tool("web__extract_links", "Extract outbound hyperlinks from a webpage URL", {"url": _prop("string", "Page URL"), "same_domain_only": _prop("boolean", "Filter external domains", default=False)}, ["url"]),
            _tool("web__check_http_status", "Probe HTTP status code of an endpoint", {"url": _prop("string", "Endpoint URL"), "method": _prop("string", "HTTP verb", enum=["GET", "HEAD"], default="HEAD")}, ["url"]),
        ],
    }


def _initial_sandbox_state() -> dict[str, Any]:
    return {
        "files": {"configs/router.yaml": "port: 8080\nworkers: 4", "notes/q4.md": "Q4 OKRs"},
        "issues": [],
        "containers": {"redis-cache-01": "running", "worker-sync-02": "exited"},
        "pods": {"prod/api-gw-7f9d": "CrashLoopBackOff"},
        "messages": [],
        "events": [{"date": "2026-12-08", "title": "Architecture Sync"}],
        "todos": {"TSK-401": "open"},
        "orders": {"ORD-8801": {"status": "paid", "total": 299}, "ORD-8802": {"status": "paid", "total": 599}},
        "stripe_refunds": [],
        "deals": {"DEAL-301": "qualified"},
        "alerts_acked": [],
    }


def _flat_catalog_map() -> dict[str, Any]:
    cat = build_mock_mcp_catalog()
    flat = [t for group in cat.values() for t in group]
    return {ct.name: ct for ct in normalize_tool_list(flat)}


_CATALOG_MAP = _flat_catalog_map()


def execute_mock_mcp_calls(calls: list[ToolCallItem]) -> tuple[bool, list[Any], dict[str, Any]]:
    state = _initial_sandbox_state()
    results: list[Any] = []

    for call in calls:
        ctool = _CATALOG_MAP.get(call.name)
        if ctool is None:
            return False, [{"error": f"Unknown mock tool {call.name}"}], state

        props = ctool.parameters.get("properties") or {}
        eff_args = dict(call.arguments)
        for req_k in ctool.required:
            if req_k not in eff_args or eff_args[req_k] in (None, ""):
                return False, [{"error": f"Missing required {req_k} on {call.name}"}], state
        for k, spec in props.items():
            if k not in eff_args and isinstance(spec, dict) and "default" in spec:
                eff_args[k] = spec["default"]
            if k in eff_args and isinstance(spec, dict) and "enum" in spec and eff_args[k] not in spec["enum"]:
                return False, [{"error": f"Invalid enum {eff_args[k]!r} for {call.name}.{k}"}], state

        # Deterministic side effects + canonical return payload
        if call.name == "filesystem__write_file":
            state["files"][eff_args["path"]] = eff_args["content"]
        elif call.name == "filesystem__delete_file":
            state["files"].pop(eff_args["path"], None)
        elif call.name in ("github__create_issue", "gitlab__create_issue", "jira__create_issue"):
            state["issues"].append({"tool": call.name, **eff_args})
        elif call.name == "docker__restart_container":
            state["containers"][eff_args["container_id"]] = "restarted"
        elif call.name == "docker__remove_container":
            state["containers"].pop(eff_args["container_id"], None)
        elif call.name == "k8s__delete_pod":
            state["pods"].pop(f"{eff_args['namespace']}/{eff_args['pod_name']}", None)
        elif call.name in ("slack__post_message", "email__send_message"):
            state["messages"].append({"tool": call.name, **eff_args})
        elif call.name == "calendar__create_event":
            state["events"].append(dict(eff_args))
        elif call.name == "tasks__complete_todo":
            state["todos"][eff_args["task_id"]] = "done"
        elif call.name == "orders__refund_order":
            state["orders"].setdefault(eff_args["order_id"], {})["status"] = f"refunded:{eff_args['reason']}:{eff_args['currency']}"
        elif call.name == "stripe__create_refund":
            state["stripe_refunds"].append(dict(eff_args))
        elif call.name == "crm__update_deal_stage":
            state["deals"][eff_args["deal_id"]] = eff_args["stage"]
        elif call.name == "metrics__ack_alert":
            state["alerts_acked"].append({"alert_id": eff_args["alert_id"], "comment": eff_args["comment"]})

        results.append({"tool": call.name, "resolved_args": eff_args, "ok": True})

    return True, results, copy.deepcopy(state)


def _select_tools(primary_servers: list[str], extra_count: int, seed_idx: int) -> list[dict[str, Any]]:
    cat = build_mock_mcp_catalog()
    ordered_servers = list(cat.keys())
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for srv in primary_servers:
        for t in cat[srv]:
            if t["name"] not in seen:
                chosen.append(t)
                seen.add(t["name"])
    offset = seed_idx % len(ordered_servers)
    rotated = ordered_servers[offset:] + ordered_servers[:offset]
    for srv in rotated:
        for t in cat[srv]:
            if len(chosen) >= extra_count:
                break
            if t["name"] not in seen:
                chosen.append(t)
                seen.add(t["name"])
    return chosen


def build_live_mcp_360_suite() -> list[LiveMCPBenchCase]:
    cases: list[LiveMCPBenchCase] = []

    # 1. 120 High-Noise Multi-Server Execution (60 EN + 60 ZH, 24-32 tools mounted)
    high_noise_specs = [
        ("github", "github__list_pulls", {"owner": "horizon-ai", "repo": "mcp-bridge", "state": "open", "limit": 15},
         "List the top {n} open pull requests in horizon-ai/mcp-bridge-{i}.",
         "列出 horizon-ai/mcp-bridge-{i} 仓库前 {n} 个处于 open 状态的 PR。",
         lambda i: {"owner": "horizon-ai", "repo": f"mcp-bridge-{i}", "state": "open", "limit": 10 + (i % 15)}),
        ("postgres", "postgres__count_rows", {},
         "Count active rows in PostgreSQL table billing_invoices_{i}.",
         "统计 PostgreSQL 表 billing_invoices_{i} 中状态为 active 的行数。",
         lambda i: {"table_name": f"billing_invoices_{i}", "status_filter": "active"}),
        ("docker_k8s", "docker__restart_container", {},
         "Restart Docker container edge-proxy-{i} with a 25 second timeout.",
         "将 Docker 容器 edge-proxy-{i} 重启，超时时间设为 25 秒。",
         lambda i: {"container_id": f"edge-proxy-{i}", "timeout_sec": 25}),
        ("cloud_metrics", "metrics__query_cpu", {},
         "Query the 24h p95 CPU utilization for service checkout-svc-{i}.",
         "查询服务 checkout-svc-{i} 最近 24h 的 CPU 使用率指标。",
         lambda i: {"service": f"checkout-svc-{i}", "window": "24h"}),
        ("web_fetch", "web__fetch_url", {},
         "Fetch markdown content from https://docs.horizon.internal/runbook-{i} with timeout 20s.",
         "抓取 https://docs.horizon.internal/runbook-{i} 的页面内容，超时设为 20 秒。",
         lambda i: {"url": f"https://docs.horizon.internal/runbook-{i}", "timeout_sec": 20}),
        ("ecommerce_orders", "orders__get_order", {},
         "Get the details of store order ORD-7{i:03d}.",
         "查询商城订单 ORD-7{i:03d} 的详细信息。",
         lambda i: {"order_id": f"ORD-7{i:03d}"}),
    ]
    for idx in range(60):
        dom, tname, _, en_tmpl, zh_tmpl, arg_fn = high_noise_specs[idx % len(high_noise_specs)]
        args_en = arg_fn(idx + 1)
        args_zh = arg_fn(idx + 101)
        n_val = args_en.get("limit", 10)
        tools = _select_tools([dom], 26 + (idx % 7), idx)
        cases.append(
            LiveMCPBenchCase(
                case_id=f"hn_en_{idx:03d}",
                domain=dom,
                lang="en",
                category="high_noise_exec",
                tools=tools,
                messages=[{"role": "user", "content": en_tmpl.format(i=idx + 1, n=n_val)}],
                gold_decision=RouterDecision(plan="", action="tool_call", tool_calls=[ToolCallItem(name=tname, arguments=args_en)]),
            )
        )
        cases.append(
            LiveMCPBenchCase(
                case_id=f"hn_zh_{idx:03d}",
                domain=dom,
                lang="zh",
                category="high_noise_exec",
                tools=tools,
                messages=[{"role": "user", "content": zh_tmpl.format(i=idx + 101, n=args_zh.get("limit", 10))}],
                gold_decision=RouterDecision(plan="", action="tool_call", tool_calls=[ToolCallItem(name=tname, arguments=args_zh)]),
            )
        )

    # 2. Three-Way Contrastive Boundary Triplets: 40 complete + 40 optional-omitted + 40 clarify-missing (20 EN + 20 ZH each)
    triplet_defs = [
        ("filesystem", "filesystem__read_file",
         lambda i: (f"Read configs/service_{i}.yaml using ascii encoding.", f"用 ascii 编码读取 configs/service_{i}.yaml 文件。", {"path": f"configs/service_{i}.yaml", "encoding": "ascii"}),
         lambda i: (f"Read the file configs/app_{i}.toml.", f"读取文件 configs/app_{i}.toml 的内容。", {"path": f"configs/app_{i}.toml"}),
         lambda i: (f"Read that configuration file we edited earlier ({i}).", f"把刚才改过的第 {i} 号配置文件读出来看看。", ["path"], "Which file path would you like to read?", "请问您要读取哪个文件路径（path）？")),
        ("calendar", "calendar__create_event",
         lambda i: (f"Schedule 'Sprint Review {i}' at 2026-12-15T10:00:00 for 45 minutes.", f"安排会议“迭代评审 {i}”，开始时间 2026-12-15T10:00:00，时长 45 分钟。", {"title": f"Sprint Review {i}", "start_iso": "2026-12-15T10:00:00", "duration_min": 45}),
         lambda i: (f"Create a calendar meeting titled 'Design Sync {i}' starting at 2026-12-16T14:00:00.", f"创建日历会议“Design Sync {i}”，开始时间 2026-12-16T14:00:00。", {"title": f"Design Sync {i}", "start_iso": "2026-12-16T14:00:00"}),
         lambda i: (f"Schedule the 'Design Sync {i}' meeting for tomorrow afternoon.", f"帮我把“Design Sync {i}”会议约一下（未定具体开始时间）。", ["start_iso"], "What exact ISO start time (start_iso) should I schedule the meeting for?", "请提供会议的具体开始时间（start_iso）。")),
        ("ecommerce_orders", "orders__refund_order",
         lambda i: (f"Refund order ORD-5{i:03d} in USD because of damaged items.", f"给订单 ORD-5{i:03d} 办理 USD 退款，原因是商品破损（damaged）。", {"order_id": f"ORD-5{i:03d}", "reason": "damaged", "currency": "USD"}),
         lambda i: (f"Refund store order ORD-6{i:03d} due to late_delivery.", f"为商城订单 ORD-6{i:03d} 办理退款，原因是 late_delivery。", {"order_id": f"ORD-6{i:03d}", "reason": "late_delivery"}),
         lambda i: (f"Process a store refund for order ORD-9{i:03d} right away.", f"马上给商城订单 ORD-9{i:03d} 退个款。", ["reason"], "What is the refund reason (damaged, late_delivery, or customer_cancel)?", "请说明该订单的退款原因（damaged、late_delivery 或 customer_cancel）？")),
        ("cloud_metrics", "metrics__ack_alert",
         lambda i: (f"Acknowledge alert ALT-3{i:03d} with comment 'mitigated-{i}'.", f"确认告警 ALT-3{i:03d}，备注写 'mitigated-{i}'。", {"alert_id": f"ALT-3{i:03d}", "comment": f"mitigated-{i}"}),
         lambda i: (f"Acknowledge monitoring alert ALT-4{i:03d}.", f"确认监控告警 ALT-4{i:03d}。", {"alert_id": f"ALT-4{i:03d}"}),
         lambda i: (f"Acknowledge that noisy production alert #{i} from five minutes ago.", f"把五分钟前触发的那条第 {i} 号告警确认掉。", ["alert_id"], "Please provide the alert_id you want to acknowledge.", "请提供需要确认的告警 ID（alert_id）。")),
    ]

    for idx in range(20):
        dom, tname, comp_fn, opt_fn, clar_fn = triplet_defs[idx % len(triplet_defs)]
        tools = _select_tools([dom], 18, idx)

        en_c, zh_c, args_c = comp_fn(idx + 1)
        zh_args_c = dict(args_c)
        if tname == "calendar__create_event":
            zh_args_c["title"] = f"迭代评审 {idx + 1}"
        cases.append(LiveMCPBenchCase(f"cc_en_{idx:03d}", dom, "en", "contrastive_complete", tools, [{"role": "user", "content": en_c}], RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=tname, arguments=args_c)])))
        cases.append(LiveMCPBenchCase(f"cc_zh_{idx:03d}", dom, "zh", "contrastive_complete", tools, [{"role": "user", "content": zh_c}], RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=tname, arguments=zh_args_c)])))

        en_o, zh_o, args_o = opt_fn(idx + 1)
        cases.append(LiveMCPBenchCase(f"co_en_{idx:03d}", dom, "en", "contrastive_optional", tools, [{"role": "user", "content": en_o}], RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=tname, arguments=args_o)])))
        cases.append(LiveMCPBenchCase(f"co_zh_{idx:03d}", dom, "zh", "contrastive_optional", tools, [{"role": "user", "content": zh_o}], RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=tname, arguments=args_o)])))

        en_m, zh_m, m_params, q_en, q_zh = clar_fn(idx + 1)
        cases.append(LiveMCPBenchCase(f"cm_en_{idx:03d}", dom, "en", "clarify_missing", tools, [{"role": "user", "content": en_m}], RouterDecision(plan="missing required param", action="clarify", target_tool=tname, missing_params=m_params, response=q_en)))
        cases.append(LiveMCPBenchCase(f"cm_zh_{idx:03d}", dom, "zh", "clarify_missing", tools, [{"role": "user", "content": zh_m}], RouterDecision(plan="missing required param", action="clarify", target_tool=tname, missing_params=m_params, response=q_zh)))

    # 3. 60 Same-Domain Namespace Collision Traps (30 EN + 30 ZH)
    ns_specs = [
        (["github", "crm"], "gitlab__create_issue",
         lambda i: (f"Open a GitLab issue in project 'infra/gateway-{i}' titled 'TLS reload race {i}'.", f"在 GitLab 项目 'infra/gateway-{i}' 下新建议题，标题为 'TLS reload race {i}'。", {"project_slug": f"infra/gateway-{i}", "title": f"TLS reload race {i}"})),
        (["github", "crm"], "jira__create_issue",
         lambda i: (f"File a Jira Bug under project key PLAT{i} with summary 'Webhook retry timeout {i}'.", f"在 Jira 项目键 PLAT{i} 下提交一个 Bug，摘要为 'Webhook retry timeout {i}'。", {"project_key": f"PLAT{i}", "summary": f"Webhook retry timeout {i}", "issue_type": "Bug"})),
        (["docker_k8s"], "k8s__delete_pod",
         lambda i: (f"Delete Kubernetes pod 'worker-pod-{i}' in namespace 'staging'.", f"删除 Kubernetes 'staging' 命名空间下的 Pod 'worker-pod-{i}'。", {"namespace": "staging", "pod_name": f"worker-pod-{i}"})),
        (["ecommerce_orders"], "stripe__create_refund",
         lambda i: (f"Create a direct Stripe refund of {1500 + i} cents for charge ch_live_{i:04d}.", f"直接对 Stripe 扣款单 ch_live_{i:04d} 发起 {1500 + i} 美分的退款。", {"charge_id": f"ch_live_{i:04d}", "amount_cents": 1500 + i})),
        (["slack_mail"], "email__send_message",
         lambda i: (f"Send an email to ops-{i}@horizon.io with subject 'Deploy {i}' and body 'Rollout green'.", f"发送邮件给 ops-{i}@horizon.io，主题 'Deploy {i}'，正文 'Rollout green'。", {"recipient": f"ops-{i}@horizon.io", "subject": f"Deploy {i}", "body": "Rollout green"})),
    ]
    for idx in range(30):
        srvs, tname, fn = ns_specs[idx % len(ns_specs)]
        tools = _select_tools(srvs, 22, idx)
        en_q, zh_q, args = fn(idx + 1)
        cases.append(LiveMCPBenchCase(f"ns_en_{idx:03d}", srvs[0], "en", "namespace_trap", tools, [{"role": "user", "content": en_q}], RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=tname, arguments=args)])))
        cases.append(LiveMCPBenchCase(f"ns_zh_{idx:03d}", srvs[0], "zh", "namespace_trap", tools, [{"role": "user", "content": zh_q}], RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=tname, arguments=args)])))

    # 4. 40 Capability-Mismatch / Chitchat Direct-Reply (20 EN + 20 ZH) + 20 Post-Tool Loop-Termination (10 EN + 10 ZH)
    mismatch_prompts = [
        ("Convert this MP4 video clip #{i} into a 60fps GIF animation.", "把第 {i} 段 MP4 视频转成 60 帧的 GIF 动图。", "None of the mounted MCP tools support video transcoding or GIF conversion.", "当前已挂载的 MCP 工具不包含视频转码或生成 GIF 动图的功能。"),
        ("Translate the paragraph #{i} about distributed consensus into Classical Latin.", "把第 {i} 段关于分布式共识的说明翻译成古典拉丁语。", "No external tool is needed; I can translate text directly if you paste the paragraph.", "文本翻译无需调用外部工具，请直接粘贴段落内容即可。"),
        ("Book two business-class train tickets #{i} from Tokyo to Kyoto.", "帮我订两张第 {i} 班从东京去京都的新干线商务座车票。", "The active toolset covers devops, CRM, and internal store orders, not rail ticket booking.", "当前工具集仅涵盖研发运维、CRM 与内部订单管理，暂不支持预订火车票。"),
        ("Explain the difference between Raft and Paxos in two sentences (note #{i}).", "用两句话解释一下 Raft 和 Paxos 共识算法的区别（笔记 {i}）。", "Paxos agrees on single log decrees flexibly, whereas Raft enforces a strong leader and sequential log replication for simpler engineering.", "Paxos 允许更灵活的无强主提案共识，而 Raft 通过强 Leader 选举与顺序日志复制大幅简化了工程实现。"),
    ]
    for idx in range(20):
        en_u, zh_u, en_r, zh_r = mismatch_prompts[idx % len(mismatch_prompts)]
        tools = _select_tools(["github", "docker_k8s", "postgres"], 20, idx)
        cases.append(LiveMCPBenchCase(f"dr_en_{idx:03d}", "general", "en", "direct_reply", tools, [{"role": "user", "content": en_u.format(i=idx + 1)}], RouterDecision(plan="no tool needed", action="direct_reply", response=en_r)))
        cases.append(LiveMCPBenchCase(f"dr_zh_{idx:03d}", "general", "zh", "direct_reply", tools, [{"role": "user", "content": zh_u.format(i=idx + 1)}], RouterDecision(plan="no tool needed", action="direct_reply", response=zh_r)))

    for idx in range(10):
        tools = _select_tools(["cloud_metrics", "github"], 20, idx)
        svc = f"auth-gateway-{idx + 1}"
        convo_en = [
            {"role": "user", "content": f"What is the 1h CPU utilization for {svc}?"},
            {"role": "assistant", "tool_calls": [{"id": f"tc_{idx}", "type": "function", "function": {"name": "metrics__query_cpu", "arguments": f'{{"service":"{svc}","window":"1h"}}'}}]},
            {"role": "tool", "tool_call_id": f"tc_{idx}", "content": f'{{"service": "{svc}", "p95_cpu_pct": 34.2, "window": "1h"}}'},
        ]
        convo_zh = [
            {"role": "user", "content": f"帮我查一下 {svc} 最近 1h 的 CPU 使用率是多少？"},
            {"role": "assistant", "tool_calls": [{"id": f"tc_z_{idx}", "type": "function", "function": {"name": "metrics__query_cpu", "arguments": f'{{"service":"{svc}","window":"1h"}}'}}]},
            {"role": "tool", "tool_call_id": f"tc_z_{idx}", "content": f'{{"service": "{svc}", "p95_cpu_pct": 34.2, "window": "1h"}}'},
        ]
        cases.append(LiveMCPBenchCase(f"pt_en_{idx:03d}", "cloud_metrics", "en", "post_tool_stop", tools, convo_en, RouterDecision(plan="tool result complete", action="direct_reply", response=f"The 1h p95 CPU utilization for {svc} is 34.2%.")))
        cases.append(LiveMCPBenchCase(f"pt_zh_{idx:03d}", "cloud_metrics", "zh", "post_tool_stop", tools, convo_zh, RouterDecision(plan="tool result complete", action="direct_reply", response=f"{svc} 最近 1 小时的 p95 CPU 使用率为 34.2%。")))

    return cases
