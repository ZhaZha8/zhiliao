#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知了 · 双智能体 —— Python 服务端（零第三方依赖）

只用 Python 标准库：python3 server.py 即可运行，不需要 pip install。
启动后打开 http://127.0.0.1:8765

服务端才做得到的五件事（这是「不只是 HTML」的意义）：
  1. 托管大模型 Key —— 使用者不用输 Key，点开就是真模型
  2. 知乎数据源适配层 —— 官方授权接入点 + 缓存 + 明确的来源标注（绝不冒充真实）
  3. SSE 流式透传 —— 同源请求，绕开浏览器 CORS，错误码翻译成人话
  4. 可验证调用日志 —— /api/stats 当场证明「这是真跑的，不是剧本」
  5. SQLite 记忆库 —— 入库问答对，检索 Top-3 注入 system prompt（/api/kb 增删查）
"""

import argparse
import ast
import json
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DATA = ROOT / "data"
CONFIG = ROOT / "config.json"
EXAMPLE = ROOT / "config.example.json"

VERSION = "9.2"
STARTED = time.time()

# 演示样本：明确标注 source='sample'，任何时候都不会冒充知乎真实数据
SAMPLE_HOT = [
    {"title": "AI 会不会取代程序员？", "heat_wan": 5823, "tag": "科技"},
    {"title": "年轻人该不该裸辞去追求热爱？", "heat_wan": 4312, "tag": "职场"},
    {"title": "每天通勤 2 小时的工作值得坚持吗？", "heat_wan": 3980, "tag": "生活"},
    {"title": "为什么越来越多人开始「数字断食」？", "heat_wan": 3512, "tag": "心理"},
    {"title": "普通家庭的孩子学 AI 还来得及吗？", "heat_wan": 2877, "tag": "教育"},
    {"title": "有哪些「反直觉」的经济学常识？", "heat_wan": 2416, "tag": "经济"},
    {"title": "长期坚持写作会给人带来哪些改变？", "heat_wan": 1988, "tag": "创作"},
]


def load_cfg():
    """配置不存在时自动用模板（无 Key）运行，保证开箱即用。"""
    base = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    if CONFIG.exists():
        try:
            user = json.loads(CONFIG.read_text(encoding="utf-8"))
            for k, v in user.items():
                if isinstance(v, dict) and isinstance(base.get(k), dict):
                    base[k].update(v)
                else:
                    base[k] = v
        except Exception as e:
            print("[warn] config.json 解析失败，使用模板配置：%s" % e, file=sys.stderr)
    # 环境变量注入（优先级最高）：托管 Key 可完全留在工程目录之外，
    # 例：ZL_LLM_KEY / ZL_LLM_URL / ZL_LLM_MODEL / ZL_LLM_MODELS_URL
    env_map = {
        "ZL_LLM_KEY": ("llm", "key"),
        "ZL_LLM_URL": ("llm", "url"),
        "ZL_LLM_MODEL": ("llm", "model"),
        "ZL_LLM_MODELS_URL": ("llm", "models_url"),
        "ZL_LLM_PROV": ("llm", "provider"),
    }
    for env_name, (sec, attr) in env_map.items():
        v = os.environ.get(env_name)
        if v:
            base.setdefault(sec, {})[attr] = v
    return base


class State:
    def __init__(self):
        self.cfg = load_cfg()
        self.lock = threading.Lock()
        self.calls = []
        self.usage = []   # Token 用量流水
        self.hot_cache = {"at": 0.0, "data": None}
        DATA.mkdir(exist_ok=True)

    def log(self, ok, kind, detail, ms, first_ms=None, chars=0):
        row = {
            "ts": time.strftime("%H:%M:%S"),
            "ok": ok,
            "kind": kind,
            "detail": detail,
            "ms": round(ms),
            "first_ms": round(first_ms) if first_ms is not None else None,
            "chars": chars,
        }
        with self.lock:
            self.calls.append(row)
            if len(self.calls) > 200:
                self.calls = self.calls[-200:]
            try:
                with (DATA / "calls.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return row

    def stats(self):
        with self.lock:
            rows = list(self.calls)
        return {
            "total": len(rows),
            "ok": sum(1 for r in rows if r["ok"]),
            "failed": sum(1 for r in rows if not r["ok"]),
            "recent": rows[-12:],
        }


    def log_usage(self, kind, pt, ct, est=False):
        """Token 用量流水：est=True 表示上游未返回 usage、按字符/4 估算（诚实标注）。"""
        row = {"ts": time.strftime("%H:%M:%S"), "kind": kind,
               "pt": int(pt or 0), "ct": int(ct or 0), "est": bool(est)}
        with self.lock:
            self.usage.append(row)
            if len(self.usage) > 500:
                self.usage = self.usage[-500:]
            try:
                with (DATA / "usage.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return row

    def usage_stats(self):
        with self.lock:
            rows = list(self.usage)
        by_kind = {}
        for r in rows:
            k = by_kind.setdefault(r["kind"], {"calls": 0, "pt": 0, "ct": 0, "est": False})
            k["calls"] += 1
            k["pt"] += r["pt"]
            k["ct"] += r["ct"]
            k["est"] = k["est"] or r["est"]
        return {"calls": len(rows),
                "pt": sum(r["pt"] for r in rows),
                "ct": sum(r["ct"] for r in rows),
                "est_any": any(r["est"] for r in rows),
                "by_kind": by_kind,
                "recent": rows[-12:]}


ST = State()


# ================================================================
# V7 · SQLite 记忆库（零依赖：sqlite3 是 Python 标准库）
#   知识库 = 用户入库的问答对 / 沉淀文档，检索结果注入 system prompt
# ================================================================
class KB:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS kb_docs(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT DEFAULT '',
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                hits INTEGER DEFAULT 0)""")

    def _conn(self):
        return sqlite3.connect(self.path)

    def _row(self, r):
        return {"id": r[0], "domain": r[1], "title": r[2], "content": r[3],
                "tags": r[4], "created_at": r[5], "hits": r[6]}

    def add(self, domain, title, content, tags):
        with self.lock:
            with self._conn() as c:
                cur = c.execute(
                    "INSERT INTO kb_docs(domain,title,content,tags,created_at) VALUES(?,?,?,?,?)",
                    (domain or "", title or "未命名", content, tags or "",
                     time.strftime("%Y-%m-%d %H:%M:%S")))
                return cur.lastrowid

    def delete(self, doc_id):
        with self.lock:
            with self._conn() as c:
                cur = c.execute("DELETE FROM kb_docs WHERE id=?", (doc_id,))
                return cur.rowcount

    def all(self, limit=200):
        with self._conn() as c:
            rows = c.execute("SELECT id,domain,title,content,tags,created_at,hits "
                             "FROM kb_docs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def count(self):
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM kb_docs").fetchone()[0]

    @staticmethod
    def terms(q):
        """中英混合分词：英文按词、中文按 2-gram（零依赖，够演示级检索用）"""
        ts = set()
        for w in re.findall(r"[A-Za-z0-9]{2,}", q):
            ts.add(w.lower())
        for w in re.findall(r"[\u4e00-\u9fff]+", q):
            if len(w) == 1:
                ts.add(w)
            else:
                for i in range(len(w) - 1):
                    ts.add(w[i:i + 2])
        return list(ts)

    def search(self, q, limit=3):
        """关键词评分检索：标题×3 + 标签×2 + 正文×1，返回 Top-N"""
        ts = self.terms(q or "")
        if not ts:
            return []
        scored = []
        for r in self.all(limit=500):
            hay = (r["title"] * 3 + r["tags"] * 2 + r["content"]).lower()
            s = sum(hay.count(t.lower()) for t in ts)
            if s > 0:
                d = dict(r)
                d["score"] = s
                scored.append(d)
        scored.sort(key=lambda x: -x["score"])
        top = scored[:limit]
        if top:  # 检索命中计数（可验证：被引用的记忆是"活"的）
            with self.lock:
                with self._conn() as c:
                    c.executemany("UPDATE kb_docs SET hits=hits+1 WHERE id=?",
                                  [(d["id"],) for d in top])
        return top


KBDB = KB(DATA / "kb.db")


def kb_block_for(messages):
    """从 messages 中取最后一条 user 消息做检索，返回（注入块, 命中列表）"""
    last_user = ""
    for m in messages:
        if m.get("role") == "user":
            last_user = str(m.get("content") or "")
    if not last_user.strip():
        return "", []
    hits = KBDB.search(last_user, limit=3)
    if not hits:
        return "", []
    lines = ["【记忆库检索 · 本地 SQLite】以下是用户之前沉淀的记忆，与你当前观点冲突时以后来的对话为准，引用时说「你之前存过的记忆」："]
    for h in hits:
        lines.append("- [%s] %s" % (h["title"], h["content"][:220].replace("\n", " ")))
    return "\n".join(lines), hits


def fetch_hotlist():
    """
    知乎数据源适配层。

    source 只有三种，界面会如实显示，不造假装的真数据：
      official —— 配置了官方数据开放平台 endpoint + token，走真实接口
      cache    —— 官方接口的成功结果在 TTL 内的缓存
      sample   —— 未获授权时的演示样本（默认）

    实测记录（2026-11-19）：未授权直连
      /api/v3/feed/topstory/hot-lists/total  -> 401
      /hot                                   -> 403
    所以「真数据」的瓶颈是授权，不是技术栈；Python 也不能凭空绕过鉴权。
    拿到官方额度后只需在 config.json 填 zhihu.endpoint / zhihu.token，
    本函数即自动切换到 official，前端与所有技能代码无需改动。
    """
    z = ST.cfg.get("zhihu", {})
    ttl = int(z.get("cache_ttl", 300))
    now = time.time()
    with ST.lock:
        cached = ST.hot_cache
        if cached["data"] and now - cached["at"] < ttl and cached["data"].get("source") == "official":
            d = dict(cached["data"])
            d["source"] = "cache"
            return d

    endpoint, token = z.get("endpoint", "").strip(), z.get("token", "").strip()
    if endpoint and token:
        try:
            # 知乎数据开放平台鉴权规格（developer.zhihu.com 文档中心，2026-11-19 实测确认）：
            #   GET /api/v1/content/hot_list
            #   Authorization: Bearer <Access Secret>
            #   X-Request-Timestamp: <秒级 Unix 时间戳>（服务端校验时效性）
            headers = {
                "Authorization": "Bearer " + token,
                "User-Agent": "zhiliao-hackathon/7.0",
                "Accept": "application/json",
                "X-Request-Timestamp": str(int(time.time())),
            }
            extra = z.get("headers") or {}
            if isinstance(extra, dict):
                headers.update({str(k): str(v) for k, v in extra.items()})
            req = urllib.request.Request(endpoint, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = json.loads(r.read().decode("utf-8", "replace"))
            items = normalize_hot(raw)
            if items:
                result = {
                    "source": "official",
                    "verified": True,
                    "note": "来自知乎数据开放平台授权接口",
                    "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "count": len(items),
                    "items": items,
                }
                with ST.lock:
                    ST.hot_cache = {"at": now, "data": result}
                return result
        except Exception as e:
            print("[warn] 官方数据源调用失败，回落演示样本：%s" % e, file=sys.stderr)

    return {
        "source": "sample",
        "verified": False,
        "note": "演示样本（未获知乎数据授权）。实测未授权直连热榜接口返回 401/403；"
                "填入 config.json 的 zhihu.endpoint + token 后自动切换为官方真实数据。",
        "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(SAMPLE_HOT),
        "items": SAMPLE_HOT,
    }


def normalize_hot(raw):
    """把不同形态的官方返回归一成 {title, heat_wan, tag}。按实际接口文档调整即可。"""
    rows = raw.get("data", raw) if isinstance(raw, dict) else raw
    if isinstance(rows, dict):
        rows = rows.get("items") or rows.get("list") or []
    out = []
    for x in rows[:50]:
        if not isinstance(x, dict):
            continue
        title = (x.get("title") or x.get("question", {}).get("title")
                 or x.get("target", {}).get("title") or "")
        if isinstance(title, dict):
            title = title.get("text", "")
        if not title:
            continue
        heat = x.get("heat") or x.get("hot_value") or x.get("detail_text") or ""
        num = 0
        try:
            num = int(float(str(heat).replace("万热度", "").replace("热度", "").strip()) or 0)
        except Exception:
            pass
        out.append({"title": str(title).strip(), "heat_wan": num, "tag": str(x.get("tag") or "热榜")})
    return out


# ================================================================
# 受控 Agent 循环 —— 工具白名单 + 轮数上限 + 轨迹留痕
#   模型自主决定「调用哪个工具、调几次」，但工具是白名单、最多 3 轮、
#   每一步落 steps[] 全留痕。闭环给了模型，缰绳留在代码（借鉴 Top16「模型无权宣布结束」）。
# ================================================================
AGENT_MAX_ROUNDS = 3


def safe_calc(expr):
    """AST 白名单求值器：只放行四则/幂/模/整除/一元正负与数字字面量。
    绝不 exec——「模型只翻译，代码才算账」（借鉴 Top16 有据平台）。"""
    ALLOW_BIN = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ALLOW_BIN):
            l, r = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
            if isinstance(node.op, ast.FloorDiv):
                return l // r
            if isinstance(node.op, ast.Mod):
                return l % r
            if isinstance(node.op, ast.Pow):
                if abs(r) > 64:
                    raise ValueError("指数过大，拒绝计算")
                return l ** r
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = ev(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        raise ValueError("表达式含白名单外的语法：%s" % type(node).__name__)

    return ev(ast.parse(str(expr).strip(), mode="eval"))


TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "query_hotlist",
        "description": "获取当前知乎热榜（Top10，含热度与来源标注）。回答热榜/热点/选题类问题前应先调用它拿真实数据，不要凭记忆编造榜单。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "search_memory",
        "description": "在用户的本地记忆库（SQLite）检索相关条目。回答与用户历史偏好/沉淀内容相关的问题时调用。",
        "parameters": {"type": "object", "properties": {"q": {"type": "string", "description": "检索关键词"}}, "required": ["q"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "get_call_stats",
        "description": "查询本服务的模型调用流水统计（总次数/成功/失败/最近记录）。用户质疑数据真实性时调用并如实转述。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "calc",
        "description": "精确四则运算器（加减乘除/幂/模/整除）。涉及数字计算时必须调用它，不要心算。",
        "parameters": {"type": "object", "properties": {"expr": {"type": "string", "description": "算术表达式，如 (1200*3)/7"}}, "required": ["expr"], "additionalProperties": False}}},
]


def run_tool(name, args_json):
    """工具执行器：白名单分发，任何异常都变成可读的 error，不抛出中断循环。"""
    try:
        args = json.loads(args_json or "{}")
        if not isinstance(args, dict):
            args = {}
    except Exception:
        args = {}
    t0 = time.time()
    try:
        if name == "query_hotlist":
            h = fetch_hotlist()
            data = {"source": h["source"], "count": h["count"],
                    "items": [{"title": it["title"], "heat_wan": it["heat_wan"], "tag": it["tag"]}
                              for it in h["items"][:10]]}
        elif name == "search_memory":
            hits = KBDB.search(str(args.get("q") or ""), limit=3)
            data = {"count": len(hits),
                    "items": [{"title": h["title"], "content": h["content"][:160], "hits": h["hits"]} for h in hits]}
        elif name == "get_call_stats":
            s = ST.stats()
            data = {"total": s["total"], "ok": s["ok"], "failed": s["failed"], "recent": s["recent"][-5:]}
        elif name == "calc":
            v = safe_calc(args.get("expr"))
            data = {"expr": str(args.get("expr")), "value": v}
        else:
            return {"ok": False, "error": "未知工具：%s" % name, "ms": 0}
        return {"ok": True, "data": data, "ms": round((time.time() - t0) * 1000)}
    except Exception as e:
        return {"ok": False, "error": str(e)[:160], "ms": round((time.time() - t0) * 1000)}


# ================================================================
# MCP：内置 stdio JSON-RPC 2.0 server + HTTP 桥（同一套工具注册表）
#   真协议真进程：python server.py --mcp 即是标准 MCP server；
#   /api/mcp/invoke 供浏览器工程台调用，与 stdio 共用 run_tool 白名单与留痕。
# ================================================================
def mcp_manifest():
    return {
        "protocol": "MCP JSON-RPC 2.0",
        "server_info": {"name": "zhiliao-mate", "version": VERSION},
        "stdio_command": "python server.py --mcp",
        "transports": ["stdio（python server.py --mcp）", "HTTP 桥（POST /api/mcp/invoke）"],
        "tools": [
            {"name": t["function"]["name"], "description": t["function"]["description"],
             "inputSchema": t["function"]["parameters"]} for t in TOOL_SPECS
        ],
        "honest_note": "第三方远端 MCP server（HTTP/SSE）接入为路线图；内置 server 与 HTTP 桥共享同一工具白名单与留痕。",
    }


def mcp_invoke(name, args):
    r = run_tool(name, json.dumps(args if isinstance(args, dict) else {}, ensure_ascii=False))
    ST.log(bool(r.get("ok")), "mcp", "工具 " + name, r.get("ms", 0))
    return r


def mcp_stdio_main():
    """stdio JSON-RPC 2.0 MCP server：一行一个请求，stdout 回响应。"""
    tools = mcp_manifest()["tools"]
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception:
            continue
        rid = req.get("id")
        method = str(req.get("method") or "")

        def reply(res):
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res},
                                        ensure_ascii=False) + "\n")
            sys.stdout.flush()

        if method == "initialize":
            reply({"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                   "serverInfo": {"name": "zhiliao-mate", "version": VERSION}})
        elif method.startswith("notifications/"):
            continue
        elif method == "tools/list":
            reply({"tools": tools})
        elif method == "tools/call":
            prm = req.get("params") or {}
            r = run_tool(str(prm.get("name") or ""), json.dumps(prm.get("arguments") or {}, ensure_ascii=False))
            reply({"content": [{"type": "text", "text": json.dumps(r, ensure_ascii=False)}],
                   "isError": not bool(r.get("ok"))})
        elif method == "ping":
            reply({})
        else:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid,
                                         "error": {"code": -32601, "message": "method not found: " + method}},
                                        ensure_ascii=False) + "\n")
            sys.stdout.flush()


# ================================================================
# 多智能体编排 /api/ensemble —— 一条请求 = 4 次真实角色化模型调用
#   每个角色 system prompt 不同，且能看到前序全部产出（真实上下文交接，不是贴纸）。
#   判定由代码解析，模型无权宣布通过；全程 /api/stats 留痕。
# ================================================================
ENSEMBLE_ROLES = [
    ("plan", "📝 知知（策划师）",
     "你是知了的创作智能体「知知」，本轮只做策划：针对选题给一个不站队、反直觉的角度 + 三段式大纲（数据层/反方层/落地层）。80 字以内，不写正文。"),
    ("cross", "🌊 了了（情报对照官）",
     "你是知了的信息智能体「了了」，本轮只做观点对照：基于前序大纲，列出正方与反方最热的各一条观点，并指出哪些句子必须标数据出处。80 字以内。"),
    ("draft", "📝 知知（主笔）",
     "你是知了的创作智能体「知知」，本轮按前序大纲与对照意见，写一段知乎回答的开头钩子与第一段，100 字以内；无数据出处的句子必须自曝「这是观点」。"),
    ("gate", "🛡 刘看山（质检闸门）",
     "你是知乎官方 IP「刘看山」，内容质检官。按社区规范与前序成稿给质检意见，最后必须单独输出一行且仅一行：判定：通过 或 判定：需修改。缺出处且未自曝则判需修改。"),
]


# ================================================================
# A2A 智能体互联 —— Agent Card + JSON-RPC（message/send / tasks/get / ping）
#   按 A2A 协议语义实现；与官方 A2A SDK 互通认证未做，如实标注。
#   起草 → 刘看山闸门两段式，判定由代码解析；/api/stats kind=a2a 留痕。
# ================================================================
A2A_TASKS = {}
_A2A_SEQ = [0]


def agent_card():
    """A2A Agent Card：GET /.well-known/agent-card.json（标准发现路径）。"""
    return {
        "name": "知了 · zhiliao",
        "description": "知乎创作者的双智能体：热榜提炼 / 回答起草 / 刘看山质检 / 受控工具循环。所有结论可由 /api/stats 与评测台当场验证。",
        "protocolVersion": "0.3.0",
        "url": "/api/a2a",
        "preferredTransport": "JSONRPC",
        "capabilities": {"streaming": False, "pushNotifications": False},
        "skills": [
            {"id": "hotlist", "name": "热榜一秒懂",
             "description": "热榜 Top3 + 每条一句为什么值得看（数据源三态诚实标注）", "examples": ["热榜上有什么"]},
            {"id": "draft", "name": "回答起草",
             "description": "选题 → 起草，记忆库 Top-3 检索注入", "examples": ["帮我写个回答"]},
            {"id": "gate", "name": "结束闸门质检",
             "description": "第二次真实模型调用，判定行由代码解析；需修改带意见回环", "examples": ["质检这篇回答"]},
            {"id": "calc", "name": "AST 计算沙箱",
             "description": "数字不进模型的嘴：白名单求值器，绝不 exec", "examples": ["(1200*3)/7"]},
        ],
        "honesty": {"verdict": "判定行由代码解析，模型无权宣布通过",
                    "streaming": "message/stream 未实现（路线图）",
                    "interop": "按 A2A 语义实现，未与官方 SDK 做互通认证"},
    }


def a2a_jsonrpc(req):
    """A2A JSON-RPC 2.0 入口（POST /api/a2a）。"""
    rid = req.get("id")
    method = str(req.get("method") or "")

    def ok_res(result):
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def err(code, msg):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": msg}}

    if method == "ping":
        return ok_res({"pong": True, "server": "zhiliao", "version": VERSION})
    if method == "tasks/get":
        prm = req.get("params") or {}
        tid = str(prm.get("taskId") or prm.get("id") or "")
        task = A2A_TASKS.get(tid)
        if not task:
            return err(-32001, "task not found: " + tid)
        return ok_res(task)
    if method == "message/send":
        llm = ST.cfg.get("llm", {})
        if not (llm.get("key") and llm.get("url") and llm.get("model")):
            return err(-32003, "未配置模型 Key：A2A message/send 需要真模型（config.json 填 llm 后重启）")
        prm = req.get("params") or {}
        msg = prm.get("message") or {}
        parts = msg.get("parts") or []
        text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
        if not text:
            text = str(prm.get("text") or "").strip()
        if not text:
            return err(-32602, "message.parts 缺少文本")
        _A2A_SEQ[0] += 1
        tid = "task-%d-%d" % (int(time.time()), _A2A_SEQ[0])
        t0 = time.time()
        try:
            draft = call_llm_json([
                {"role": "system",
                 "content": "你是知了的创作智能体「知知」，针对用户消息写一段知乎回答开头，100 字以内；无数据出处的句子必须自曝「这是观点」。"},
                {"role": "user", "content": text[:1200]}])
            gate = call_llm_json([
                {"role": "system",
                 "content": "你是知乎官方 IP「刘看山」，内容质检官。对成稿按社区规范给质检意见，最后必须单独输出一行且仅一行：判定：通过 或 判定：需修改。"},
                {"role": "user", "content": str(draft.get("content", ""))[:1200]}])
            gate_text = str(gate.get("content", ""))
            verdict = "通过" if "判定：通过" in gate_text else "需修改"
        except Exception as e:
            ST.log(False, "a2a", str(e)[:120], (time.time() - t0) * 1000)
            return err(-32000, "上游调用失败：" + str(e)[:120])
        task = {
            "id": tid, "kind": "task", "protocolVersion": "0.3.0",
            "status": {"state": "completed"},
            "verdict": verdict, "model": llm.get("model", ""),
            "ms": round((time.time() - t0) * 1000),
            "history": [
                {"role": "user", "parts": [{"type": "text", "text": text}]},
                {"role": "agent", "parts": [
                    {"type": "text", "text": str(draft.get("content", ""))[:2000]},
                    {"type": "text", "text": "🛡 质检判定：" + verdict + "（判定行由代码解析，模型无权宣布结束）"},
                ]},
            ],
        }
        A2A_TASKS[tid] = task
        ST.log(True, "a2a", "%s · 判定 %s" % (llm.get("model", ""), verdict), task["ms"])
        return ok_res(task)
    return err(-32601, "method not found: " + method +
               "（已实现：message/send / tasks/get / ping；message/stream 为路线图）")


# ================================================================
# 世界模型 · 环境仿真器 /api/worldsim
#   热点半衰期热度模型（知乎创作经验口径 half-life≈3h）+ 最佳发布窗口。
#   仿真口径诚实标注：非平台真实数据，官方授权后自动切换真实曲线。
# ================================================================
def world_sim(topic):
    t0 = time.time()
    topic = (topic or "").strip() or "示例话题"
    half = 3.0
    minutes = [0, 15, 30, 60, 90, 120, 180, 240]
    curve = [{"min": m, "heat": round(100 * (0.5 ** ((m / 60.0) / half)), 1)} for m in minutes]
    window = next((c["min"] for c in curve if c["heat"] >= 70), 180)
    ST.log(True, "worldsim", topic, (time.time() - t0) * 1000)
    return {"topic": topic,
            "model": "指数衰减热度模型：heat = 100 × 0.5^(t/3h)（知乎创作经验口径，半衰期≈3h）",
            "curve": curve,
            "best_publish_window": "看到热点后 %d 分钟内" % window,
            "advice": "窗口内完成「热榜 → 发布」；超过半衰期后，同等质量内容的曝光显著衰减——知了把这条链路压到 20 分钟，就是为抢这个窗口。",
            "source": "仿真模型（演示样本口径）", "verified": False,
            "note": "热度为半衰期模型仿真输出，非平台真实数据；开放平台授权后自动切换真实曲线。"}


def call_llm_json(messages, tools=None, temperature=0.3, max_tokens=2000):
    """非流式上游调用（Agent 循环 / 编排 / 任务规划 / 自动化共用），返回 message dict。
    推理模型兼容：reasoning_content（思考）会消耗 max_tokens 预算，正文可能为空——
    检测到「正文空但思考非空 / finish_reason=length」时加大预算重试一次，绝不拿思考冒充正文。"""
    llm = ST.cfg.get("llm", {})

    def _call(mt):
        body = {"model": llm.get("model") or "", "messages": messages,
                "temperature": temperature, "max_tokens": mt, "stream": False}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        req = urllib.request.Request(
            llm.get("url", ""), data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + llm.get("key", "")},
            method="POST")
        with urllib.request.urlopen(req, timeout=95) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def _usage(j):
        u = j.get("usage") or {}
        if u:
            ST.log_usage("llm", u.get("prompt_tokens", 0), u.get("completion_tokens", 0))

    j = _call(max_tokens)
    _usage(j)
    msg = (j.get("choices") or [{}])[0].get("message") or {}
    fr = (j.get("choices") or [{}])[0].get("finish_reason")
    content = str(msg.get("content") or "")
    if not content.strip() and (msg.get("reasoning_content") or fr == "length"):
        mt2 = min(max(max_tokens * 3, 4000), 16000)
        j = _call(mt2)
        _usage(j)
        msg = (j.get("choices") or [{}])[0].get("message") or {}
    if not isinstance(msg.get("content"), str):
        msg["content"] = ""
    return msg


# ================================================================
# 自动化（能力中枢第四页签）—— SQLite 定时任务
#   诚实边界：间隔触发（20s 巡检），非 cron 精度；服务端不在线时不执行，面板会如实标注。
# ================================================================
class AUTO:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS automations(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                interval_min INTEGER DEFAULT 60,
                prompt TEXT NOT NULL,
                enabled INTEGER DEFAULT 1,
                last_run TEXT DEFAULT '',
                last_output TEXT DEFAULT '')""")
            # V9.2 升级：暂停开关 + 运行次数 + 历史留痕（老库 ALTER 迁移，失败即已存在）
            for col, ddl in (("paused", "ALTER TABLE automations ADD COLUMN paused INTEGER DEFAULT 0"),
                             ("run_count", "ALTER TABLE automations ADD COLUMN run_count INTEGER DEFAULT 0"),
                             ("history", "ALTER TABLE automations ADD COLUMN history TEXT DEFAULT '[]'")):
                try:
                    c.execute(ddl)
                except Exception:
                    pass

    def _conn(self):
        return sqlite3.connect(self.path)

    def _row(self, r):
        try:
            hist = json.loads(r[9]) if r[9] else []
        except Exception:
            hist = []
        hist = hist if isinstance(hist, list) else []
        nxt = ""
        if r[4] and not r[7]:
            try:
                ts = time.mktime(time.strptime(r[5], "%Y-%m-%d %H:%M:%S")) if r[5] else 0
                nxt = (time.strftime("%m-%d %H:%M", time.localtime(ts + r[2] * 60))
                       if ts else "待首次巡检（约 20s 内）")
            except Exception:
                nxt = ""
        return {"id": r[0], "name": r[1], "interval_min": r[2], "prompt": r[3],
                "enabled": bool(r[4]), "last_run": r[5], "last_output": r[6],
                "last_ok": bool(r[6]) and not str(r[6]).startswith("⚠️"),
                "paused": bool(r[7]), "run_count": r[8] or 0,
                "history": hist[-5:], "next_run": nxt}

    def list(self):
        with self._conn() as c:
            return [self._row(r) for r in c.execute(
                "SELECT id,name,interval_min,prompt,enabled,last_run,last_output,"
                "paused,run_count,history "
                "FROM automations ORDER BY id DESC").fetchall()]

    def add(self, name, interval_min, prompt):
        with self.lock:
            with self._conn() as c:
                cur = c.execute("INSERT INTO automations(name,interval_min,prompt,enabled) VALUES(?,?,?,1)",
                                (name or "未命名任务", max(1, int(interval_min or 60)), prompt))
                return cur.lastrowid

    def pause(self, i, flag):
        """V9.2：暂停/恢复一条自动化（paused=1 时调度器跳过，不执行）。"""
        with self.lock:
            with self._conn() as c:
                return c.execute("UPDATE automations SET paused=? WHERE id=?",
                                 (1 if flag else 0, i)).rowcount

    def delete(self, i):
        with self.lock:
            with self._conn() as c:
                return c.execute("DELETE FROM automations WHERE id=?", (i,)).rowcount

    def get(self, i):
        with self._conn() as c:
            r = c.execute("SELECT id,name,interval_min,prompt,enabled,last_run,last_output,"
                          "paused,run_count,history "
                          "FROM automations WHERE id=?", (i,)).fetchone()
        return self._row(r) if r else None

    def due(self):
        now = time.time()
        out = []
        for j in self.list():
            if not j["enabled"] or j.get("paused"):
                continue
            try:
                ts = time.mktime(time.strptime(j["last_run"], "%Y-%m-%d %H:%M:%S")) if j["last_run"] else 0
            except Exception:
                ts = 0
            if now - ts >= j["interval_min"] * 60:
                out.append(j)
        return out

    def finish(self, i, output):
        with self.lock:
            with self._conn() as c:
                row = c.execute("SELECT run_count,history FROM automations WHERE id=?", (i,)).fetchone()
                try:
                    hist = json.loads(row[1]) if row and row[1] else []
                except Exception:
                    hist = []
                hist = hist if isinstance(hist, list) else []
                hist.append({"t": time.strftime("%m-%d %H:%M"), "out": str(output)[:200]})
                c.execute("UPDATE automations SET last_run=?, last_output=?, run_count=?, history=? WHERE id=?",
                          (time.strftime("%Y-%m-%d %H:%M:%S"), output,
                           ((row[0] or 0) + 1) if row else 1,
                           json.dumps(hist[-5:], ensure_ascii=False), i))


AUTODB = AUTO(DATA / "kb.db")


# ================================================================
# 任务规划 —— 目标 → 步骤清单 → 受控逐步执行
#   诚实边界：拆解 = 真模型结构化输出（JSON 由代码解析校验，非法即回落）；
#   执行 = 单步受控生成（无自由工具循环），步数 3-6 上限写死；
#   无 Key 拆解回落内置模板并如实标注 planned_by=builtin。
# ================================================================
class PLAN:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS plans(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                goal TEXT NOT NULL,
                title TEXT DEFAULT '',
                status TEXT DEFAULT 'planned',
                planned_by TEXT DEFAULT '',
                steps TEXT DEFAULT '[]',
                summary TEXT DEFAULT '',
                created_at TEXT DEFAULT '',
                updated_at TEXT DEFAULT '')""")

    def _conn(self):
        return sqlite3.connect(self.path)

    @staticmethod
    def _now():
        return time.strftime("%Y-%m-%d %H:%M:%S")

    def _row(self, r):
        try:
            steps = json.loads(r[5])
        except Exception:
            steps = []
        steps = steps if isinstance(steps, list) else []
        done = sum(1 for s in steps if s.get("status") == "done")
        blocked = sum(1 for s in steps if s.get("status") == "blocked")
        return {"id": r[0], "goal": r[1], "title": r[2], "status": r[3],
                "planned_by": r[4], "steps": steps, "summary": r[6],
                "done": done, "blocked": blocked, "total": len(steps),
                "created_at": r[7], "updated_at": r[8]}

    def list(self):
        with self._conn() as c:
            return [self._row(r) for r in c.execute(
                "SELECT id,goal,title,status,planned_by,steps,summary,created_at,updated_at "
                "FROM plans ORDER BY id DESC LIMIT 50").fetchall()]

    def get(self, i):
        with self._conn() as c:
            r = c.execute("SELECT id,goal,title,status,planned_by,steps,summary,created_at,updated_at "
                          "FROM plans WHERE id=?", (i,)).fetchone()
        return self._row(r) if r else None

    def delete(self, i):
        with self.lock:
            with self._conn() as c:
                return c.execute("DELETE FROM plans WHERE id=?", (i,)).rowcount

    def create(self, goal, title, steps, planned_by):
        steps = [{"title": str(s.get("title", ""))[:40], "detail": str(s.get("detail", ""))[:120],
                  "status": "todo", "result": ""} for s in steps]
        with self.lock:
            with self._conn() as c:
                cur = c.execute(
                    "INSERT INTO plans(goal,title,status,planned_by,steps,created_at,updated_at) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (goal, title, "planned", planned_by, json.dumps(steps, ensure_ascii=False),
                     self._now(), self._now()))
                return cur.lastrowid

    def set_step(self, pid, idx, status, result):
        with self.lock:
            with self._conn() as c:
                r = c.execute("SELECT steps FROM plans WHERE id=?", (pid,)).fetchone()
                if not r:
                    return None
                try:
                    steps = json.loads(r[0])
                except Exception:
                    return None
                if not (0 <= idx < len(steps)):
                    return None
                steps[idx]["status"] = status
                steps[idx]["result"] = str(result)[:600]
                done = sum(1 for s in steps if s.get("status") == "done")
                new_status = "done" if done == len(steps) else "running"
                c.execute("UPDATE plans SET steps=?, status=?, updated_at=? WHERE id=?",
                          (json.dumps(steps, ensure_ascii=False), new_status, self._now(), pid))
        return self.get(pid)

    def set_summary(self, pid, summary):
        with self.lock:
            with self._conn() as c:
                c.execute("UPDATE plans SET summary=?, updated_at=? WHERE id=?",
                          (str(summary)[:800], self._now(), pid))
        return self.get(pid)


PLANDB = PLAN(DATA / "kb.db")


def _json_block(text):
    """从模型输出里抠出第一个 JSON 对象（容忍代码围栏/前后废话）。"""
    m = re.search(r"\{[\s\S]*\}", str(text))
    if not m:
        raise ValueError("no json")
    return json.loads(m.group(0))


def plan_builtin(goal):
    """无 Key 回落：内置拆解模板（诚实标注，不冒充模型规划）。"""
    return {"title": "计划：" + goal[:20], "steps": [
        {"title": "拆解目标", "detail": "明确「%s」要产出什么、验收标准是什么" % goal[:24]},
        {"title": "收集素材", "detail": "拉热榜与记忆库检索相关上下文"},
        {"title": "逐步执行", "detail": "按优先级完成核心产出（写作/计算/整理）"},
        {"title": "检查交付", "detail": "对照验收标准自检，整理成可交付结果"},
    ]}


def plan_create(goal):
    t0 = time.time()
    llm = ST.cfg.get("llm", {})
    title, steps, planned_by = "", [], ""
    if llm.get("key"):
        try:
            msg = call_llm_json([
                {"role": "system", "content": "你是「知了」的任务规划器。把用户目标拆解为 3-6 个可执行步骤，"
                                              "输出严格 JSON：{\"title\":\"简短计划名(16字内)\",\"steps\":["
                                              "{\"title\":\"步骤名(12字内)\",\"detail\":\"怎么做(60字内)\"}]}。"
                                              "只输出 JSON，不要多余文字。"},
                {"role": "user", "content": goal}], temperature=0.2, max_tokens=800)
            data = _json_block(msg.get("content", ""))
            raw = data.get("steps") or []
            assert isinstance(raw, list) and 3 <= len(raw) <= 6, "步骤数须 3-6"
            for s in raw:
                assert isinstance(s, dict) and s.get("title"), "步骤缺 title"
            title, steps, planned_by = str(data.get("title", ""))[:30], raw, llm.get("model", "")
            ST.log(True, "plan", "%s · %d 步" % (planned_by, len(steps)), (time.time() - t0) * 1000)
        except Exception as e:
            ST.log(False, "plan", str(e)[:120], (time.time() - t0) * 1000)
    if not steps:
        b = plan_builtin(goal)
        title, steps, planned_by = b["title"], b["steps"], "builtin-template（未接模型）"
    pid = PLANDB.create(goal, title, steps, planned_by)
    return PLANDB.get(pid)


def plan_run_step(pid, idx):
    """受控执行单步：真模型生成结果，结尾判定行由代码解析。"""
    t0 = time.time()
    llm = ST.cfg.get("llm", {})
    if not llm.get("key"):
        return {"error": "未配置模型 Key：任务执行需要真模型（config.json 填 llm.key 后重启）", "code": 503}
    p = PLANDB.get(pid)
    if not p:
        return {"error": "计划不存在", "code": 404}
    if not (0 <= idx < p["total"]):
        return {"error": "步骤序号超出范围（0-%d）" % (p["total"] - 1), "code": 400}
    prev = ""
    for i, s in enumerate(p["steps"]):
        if i < idx and s.get("result"):
            prev += "步骤%d「%s」结果：%s\n" % (i + 1, s["title"], s["result"][:120])
    sys = ("你是「知了」的任务执行器。当前是计划「%s」的第 %d/%d 步「%s」（做法：%s）。"
           "结合已有前序结果，输出本步执行结果（200 字内，可含要点列表）。"
           "最后一行必须是「✅ 完成」或「⚠️ 受阻：<一句话原因>」。") % (
        p["goal"][:40], idx + 1, p["total"], p["steps"][idx]["title"], p["steps"][idx]["detail"])
    try:
        msg = call_llm_json([{"role": "system", "content": sys},
                             {"role": "user", "content": prev or "（无前序结果，直接执行本步）"}],
                            temperature=0.3, max_tokens=600)
        content = str(msg.get("content", "")).strip()
        verdict = "done" if ("✅ 完成" in content or "✅完成" in content) else "blocked"
        np = PLANDB.set_step(pid, idx, verdict, content)
        ST.log(verdict == "done", "plan_run", "%s · 步骤%d %s" % (llm.get("model", ""), idx + 1, verdict),
               (time.time() - t0) * 1000)
        return {"ok": True, "plan": np, "step": idx}
    except Exception as e:
        ST.log(False, "plan_run", str(e)[:120], (time.time() - t0) * 1000)
        return {"error": human_error(getattr(e, "code", 500), str(e)), "code": 502}


def plan_summary(pid):
    """全部步骤完成后生成收尾总结（真模型；失败静默留空）。"""
    p = PLANDB.get(pid)
    llm = ST.cfg.get("llm", {})
    if not p or not llm.get("key"):
        return
    txt = "\n".join("「%s」：%s" % (s["title"], (s.get("result") or "")[:100]) for s in p["steps"])
    try:
        msg = call_llm_json([
            {"role": "system", "content": "你是「知了」。用 3 句话总结以下任务计划的执行情况：完成了什么、"
                                          "哪里受阻、下一步建议。"},
            {"role": "user", "content": "目标：%s\n%s" % (p["goal"], txt)}], max_tokens=400)
        PLANDB.set_summary(pid, str(msg.get("content", ""))[:600])
    except Exception:
        pass


def run_automation(job):
    """执行一条自动化：热榜上下文 + 任务 prompt → 真模型 → 结果落库。无 Key 时如实记录。"""
    llm = ST.cfg.get("llm", {})
    if not llm.get("key"):
        AUTODB.finish(job["id"], "⚠️ 服务端未配置模型 Key，本次未执行。")
        return False
    h = fetch_hotlist()
    hot = "；".join("%s(%s万)" % (it["title"], it["heat_wan"]) for it in h["items"][:5])
    sys = ("你是「知了」的自动化执行器：按任务要求产出简洁结果（300 字内），"
           "数据来源如实标注（当前热榜 source=%s），拿不到的数据如实说明。" % h["source"])
    try:
        msg = call_llm_json([{"role": "system", "content": sys},
                             {"role": "user", "content": "当前热榜前五：%s\n\n任务：%s" % (hot, job["prompt"])}],
                            temperature=0.5, max_tokens=800)
        out = str(msg.get("content") or "").strip()[:1200]
        AUTODB.finish(job["id"], out or "⚠️ 模型返回为空")
        return True
    except Exception as e:
        AUTODB.finish(job["id"], "⚠️ 执行失败：%s" % str(e)[:160])
        return False


def auto_scheduler():
    while True:
        time.sleep(20)
        try:
            for job in AUTODB.due():
                print("[auto] 执行定时任务 #%d %s" % (job["id"], job["name"]))
                run_automation(job)
        except Exception as e:
            print("[auto] 调度异常：%s" % e, file=sys.stderr)


def human_error(code, detail):
    d = str(detail)
    if code in (401, 403):
        return "服务端 Key 无效/无权限（%s）。阿里 sk-sp- Token Plan 型 Key 必须配专属域名。" % code
    if code == 404:
        return "模型名或接口路径不存在（404）——点「拉取模型列表」选一个正确的。"
    if code == 429:
        return "触发限流（429）：额度用完或并发过高，稍等重试。"
    if "insufficient" in d or "quota" in d or "balance" in d:
        return "账户余额/额度不足。"
    return "上游返回 HTTP %s：%s" % (code, d[:180])


class Handler(BaseHTTPRequestHandler):
    server_version = "Zhiliao/%s" % VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if os.environ.get("ZL_QUIET"):
            return
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    # ---------- 基础响应 ----------
    def _cors_guard(self):
        # 不设置任何 Access-Control-Allow-*：只允许同源调用，天然挡住外部站点盗用本机服务
        pass

    def json_response(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def sse_begin(self):
        # HTTP/1.1 无 Content-Length 时必须显式声明连接结束，否则浏览器会一直等流关闭，
        # 前端 SSE reader 永远拿不到 done，ok() 回调不触发（内容渲染了但流程卡住）。
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

    # ---------- GET ----------
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/health":
            llm = ST.cfg.get("llm", {})
            ready = bool(llm.get("key") and llm.get("url") and llm.get("model"))
            return self.json_response(200, {
                "app": "zhiliao", "version": VERSION,
                "llm": ready,
                "provider": llm.get("provider", ""),
                "model": llm.get("model", ""),
                "key_masked": (llm.get("key", "")[:6] + "****" + llm.get("key", "")[-4:]) if ready else "",
                "source": fetch_hotlist()["source"],
                "kb_docs": KBDB.count(),
                "uptime_s": round(time.time() - STARTED),
                "stats": ST.stats()["total"],
            })
        if path == "/api/hotlist":
            return self.json_response(200, fetch_hotlist())
        if path == "/api/stats":
            return self.json_response(200, ST.stats())
        if path == "/api/usage":
            return self.json_response(200, ST.usage_stats())
        if path == "/api/mcp":
            return self.json_response(200, mcp_manifest())
        if path == "/.well-known/agent-card.json":
            return self.json_response(200, agent_card())
        if path == "/api/worldsim":
            from urllib.parse import parse_qs, urlparse
            topic = ""
            if "?" in self.path:
                qs = parse_qs(urlparse(self.path).query)
                topic = (qs.get("topic") or [""])[0]
            return self.json_response(200, world_sim(topic))
        if path == "/api/kb":
            q = ""
            if "?" in self.path:
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                q = (qs.get("q") or [""])[0]
            if q.strip():
                hits = KBDB.search(q, limit=10)
                return self.json_response(200, {"count": len(hits), "q": q, "items": hits})
            items = KBDB.all()
            return self.json_response(200, {"count": len(items), "items": items})
        if path == "/api/automation":
            return self.json_response(200, AUTODB.list())
        if path == "/api/plans":
            return self.json_response(200, {"count": len(PLANDB.list()), "items": PLANDB.list()})
        if path == "/api/plan":
            from urllib.parse import parse_qs, urlparse
            pid = 0
            if "?" in self.path:
                qs = parse_qs(urlparse(self.path).query)
                try:
                    pid = int((qs.get("id") or ["0"])[0])
                except ValueError:
                    pid = 0
            if pid <= 0:
                return self.json_response(400, {"error": "缺少 ?id="})
            p = PLANDB.get(pid)
            if not p:
                return self.json_response(404, {"error": "计划不存在"})
            return self.json_response(200, p)
        if path == "/api/models":
            return self.proxy_models()
        if path in ("/favicon.ico", "/favicon.png"):
            self.send_response(204)
            self.end_headers()
            return
        return self.serve_static(path)

    def serve_static(self, path):
        if path in ("/", ""):
            path = "/index.html"
        # 路径穿越防护
        rel = path.lstrip("/")
        target = (WEB / rel).resolve()
        if not str(target).startswith(str(WEB.resolve())):
            return self.json_response(403, {"error": "forbidden"})
        if not target.is_file():
            return self.json_response(404, {"error": "not found: " + rel})
        mime = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".png": "image/png", ".jpg": "image/jpeg",
                ".svg": "image/svg+xml", ".json": "application/json; charset=utf-8"}.get(
                    target.suffix.lower(), "application/octet-stream")
        b = target.read_bytes()
        if target.name == "index.html":
            # 只在 Python 服务端托管的这份 HTML 里注入标记；静态部署版保留注释，
            # 前端因此不发起任何 /api 探测，天然零 404 噪音。
            b = b.replace(b"/*__ZL_SERVER_FLAG__*/", b"window.__ZL_SERVER__ = true;")
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(b)

    def proxy_models(self):
        llm = ST.cfg.get("llm", {})
        if not llm.get("key"):
            return self.json_response(503, {"error": "服务端未配置模型 Key"})
        url = llm.get("models_url") or llm.get("url", "").replace("/chat/completions", "") + "/models"
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer " + llm["key"]})
            with urllib.request.urlopen(req, timeout=20) as r:
                return self.json_response(200, json.loads(r.read().decode("utf-8", "replace")))
        except Exception as e:
            return self.json_response(502, {"error": human_error(getattr(e, "code", 502), str(e))})

    # ---------- POST ----------
    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/plan":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
            except Exception as e:
                return self.json_response(400, {"error": "bad json: %s" % e})
            goal = str(payload.get("goal") or "").strip()
            if not goal:
                return self.json_response(400, {"error": "goal 不能为空——告诉我你想完成什么"})
            if len(goal) > 200:
                return self.json_response(400, {"error": "goal 请控制在 200 字内"})
            return self.json_response(200, {"ok": True, "plan": plan_create(goal)})
        if path == "/api/plan/run":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
            except Exception as e:
                return self.json_response(400, {"error": "bad json: %s" % e})
            try:
                pid, idx = int(payload.get("id") or 0), int(payload.get("step") or 0)
            except (TypeError, ValueError):
                return self.json_response(400, {"error": "id/step 须为整数"})
            r = plan_run_step(pid, idx)
            code = r.pop("code", None)
            if r.get("ok") and code is None and isinstance(r.get("plan"), dict) \
                    and r["plan"].get("status") == "done" and not r["plan"].get("summary"):
                plan_summary(pid)
                r["plan"] = PLANDB.get(pid)
            return self.json_response(code or 200, r)
        if path == "/api/kb":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
            except Exception as e:
                return self.json_response(400, {"error": "bad json: %s" % e})
            content = str(payload.get("content") or "").strip()
            if not content:
                return self.json_response(400, {"error": "content 不能为空"})
            doc_id = KBDB.add(str(payload.get("domain") or ""), str(payload.get("title") or "未命名"),
                              content, str(payload.get("tags") or ""))
            return self.json_response(200, {"ok": True, "id": doc_id, "total": KBDB.count()})
        if path == "/api/agent":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
            except Exception as e:
                return self.json_response(400, {"error": "bad json: %s" % e})
            return self.proxy_agent(payload)
        if path == "/api/ensemble":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
            except Exception as e:
                return self.json_response(400, {"error": "bad json: %s" % e})
            return self.proxy_ensemble(payload)
        if path == "/api/vision":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
            except Exception as e:
                return self.json_response(400, {"error": "bad json: %s" % e})
            return self.proxy_vision(payload)
        if path == "/api/mcp/invoke":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
            except Exception as e:
                return self.json_response(400, {"error": "bad json: %s" % e})
            name = str(payload.get("tool") or "")
            if not name:
                return self.json_response(400, {"error": "tool 不能为空"})
            return self.json_response(200, mcp_invoke(name, payload.get("args") or {}))
        if path == "/api/a2a":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
            except Exception as e:
                return self.json_response(400, {"error": "bad json: %s" % e})
            return self.json_response(200, a2a_jsonrpc(payload))
        if path in ("/api/automation", "/api/automation/run", "/api/automation/pause"):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
            except Exception as e:
                return self.json_response(400, {"error": "bad json: %s" % e})
            if path == "/api/automation/run":
                jid = 0
                try:
                    jid = int(payload.get("id") or 0)
                except (TypeError, ValueError):
                    jid = 0
                job = AUTODB.get(jid) if jid > 0 else None
                if not job:
                    return self.json_response(404, {"error": "任务不存在"})
                okflag = run_automation(job)
                return self.json_response(200, {"ok": okflag, "job": AUTODB.get(jid)})
            if path == "/api/automation/pause":
                jid = 0
                try:
                    jid = int(payload.get("id") or 0)
                except (TypeError, ValueError):
                    jid = 0
                job = AUTODB.get(jid) if jid > 0 else None
                if not job:
                    return self.json_response(404, {"error": "任务不存在"})
                flag = bool(payload.get("paused"))
                n = AUTODB.pause(jid, flag)
                return self.json_response(200, {"ok": bool(n), "job": AUTODB.get(jid)})
            prompt = str(payload.get("prompt") or "").strip()
            if not prompt:
                return self.json_response(400, {"error": "prompt 不能为空"})
            try:
                interval = int(payload.get("interval_min") or 60)
            except (TypeError, ValueError):
                interval = 60
            aid = AUTODB.add(str(payload.get("name") or "未命名任务"), interval, prompt)
            return self.json_response(200, {"ok": True, "id": aid, "total": len(AUTODB.list())})
        if path != "/api/chat":
            return self.json_response(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8", "replace")) if n else {}
        except Exception as e:
            return self.json_response(400, {"error": "bad json: %s" % e})
        return self.proxy_chat(payload)

    def proxy_chat(self, payload):
        llm = ST.cfg.get("llm", {})
        key = llm.get("key", "").strip()
        url = llm.get("url", "").strip()
        if not key or not url:
            return self.json_response(503, {
                "error": "服务端未配置模型 Key：把 config.example.json 复制为 config.json，填写 llm.key / llm.url / llm.model 后重启。"
            })
        body = {
            "model": llm.get("model") or payload.get("model") or "",
            "messages": payload.get("messages", []),
            "temperature": payload.get("temperature", 0.7),
            "max_tokens": min(max(int(payload.get("max_tokens", 3000)), 2000), 12000),
            "stream": True,
        }
        # V7 · 记忆库检索注入：命中则插一条 system 消息（紧随人设 system 之后）
        kb_block, kb_hits = kb_block_for(body["messages"])
        if kb_block:
            body["messages"] = [body["messages"][0], {"role": "system", "content": kb_block}] \
                + body["messages"][1:] if body["messages"] else [{"role": "system", "content": kb_block}]
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + key,
                     "Accept": "text/event-stream"},
            method="POST",
        )
        t0 = time.time()
        try:
            resp = urllib.request.urlopen(req, timeout=95)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            ST.log(False, "chat", "HTTP %s" % e.code, (time.time() - t0) * 1000)
            return self.json_response(e.code, {"error": human_error(e.code, detail)})
        except Exception as e:
            ST.log(False, "chat", str(e)[:120], (time.time() - t0) * 1000)
            return self.json_response(502, {"error": "上游连接失败：%s" % str(e)[:160]})

        # 连接成功后才切到 SSE，保证失败时前端能拿到可读的 JSON 错误
        self.sse_begin()
        # V7 · 记忆命中元数据：一条不含 choices 的 data 事件，旧前端自动忽略，新前端展示徽标
        if kb_hits:
            meta = {"kb": {"hits": len(kb_hits), "titles": [h["title"] for h in kb_hits]}}
            self.wfile.write(("data: " + json.dumps(meta, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()
        ctype = resp.headers.get("Content-Type", "")
        first_ms, chars = None, 0
        last_usage = None   # 上游在最后一个 chunk 带 usage 时为真数
        try:
            if "event-stream" not in ctype:
                # 上游不支持流式 -> 转成一条 SSE delta，前端解析逻辑不变
                raw = resp.read().decode("utf-8", "replace")
                try:
                    j = json.loads(raw)
                    content = j["choices"][0]["message"]["content"]
                    last_usage = j.get("usage")
                except Exception:
                    content = raw[:600]
                first_ms = (time.time() - t0) * 1000
                chars = len(content)
                chunk = {"choices": [{"delta": {"content": content}}]}
                self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                saw_done = False
                for line in resp:
                    if not line:
                        break
                    if first_ms is None:
                        first_ms = (time.time() - t0) * 1000
                    self.wfile.write(line)
                    self.wfile.flush()
                    s = line.decode("utf-8", "replace")
                    if "[DONE]" in s:
                        saw_done = True
                    elif s.startswith("data:"):
                        try:
                            d = json.loads(s[5:].strip())
                            chars += len((d["choices"][0].get("delta") or {}).get("content") or "")
                            if d.get("usage"):
                                last_usage = d["usage"]
                        except Exception:
                            pass
                if not saw_done:
                    # 上游没发结束标记时补一条，前端解析逻辑保持一致
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            ST.log(False, "chat", "客户端中断", (time.time() - t0) * 1000, first_ms, chars)
            return
        except Exception as e:
            ST.log(False, "chat", str(e)[:120], (time.time() - t0) * 1000, first_ms, chars)
            return
        finally:
            try:
                resp.close()
            except Exception:
                pass
        ST.log(True, "chat", body["model"], (time.time() - t0) * 1000, first_ms, chars)
        # Token 用量：真 usage 优先，无则字符/4 估算（est 标注）
        if last_usage:
            ST.log_usage("chat", last_usage.get("prompt_tokens", 0), last_usage.get("completion_tokens", 0))
        else:
            in_chars = sum(len(m.get("content")) for m in body["messages"]
                           if isinstance(m.get("content"), str))
            ST.log_usage("chat", in_chars // 4, chars // 4, est=True)

    def proxy_agent(self, payload):
        """受控 Agent 循环：模型自主决定工具调用，白名单 + 3 轮上限 + 轨迹留痕。"""
        llm = ST.cfg.get("llm", {})
        if not llm.get("key") or not llm.get("url"):
            return self.json_response(503, {
                "error": "服务端未配置模型 Key：Agent 模式需要真模型（config.json 填 llm.key 后重启）。"})
        user_msgs = [m for m in payload.get("messages", [])
                     if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
        if not user_msgs:
            return self.json_response(400, {"error": "messages 不能为空"})
        sys = ("你是「知了」双智能体的 Agent 内核。你可以调用工具获取真实数据："
               "涉及热榜/热点/选题先调 query_hotlist；涉及用户历史记忆先调 search_memory；"
               "涉及数字计算必须调 calc，不要心算；用户质疑数据真实性可调 get_call_stats 并如实转述。"
               "工具返回的数据要如实引用并标注来源（含 source 标注）；拿不到就说拿不到，绝不编造。"
               "工具调用最多 3 轮，拿到足够信息后给出简洁中文回答。")
        # 连贯记忆：循环前自动检索记忆库，把相关条目注入 system prompt（检索来源如实标注）
        latest_user = next((m.get("content") for m in reversed(user_msgs)
                            if m.get("role") == "user" and m.get("content")), "")
        try:
            mem = run_tool("search_memory", json.dumps({"q": str(latest_user)[:40]}))
            items = ((mem.get("data") or {}).get("items") or [])[:3]
            if items:
                sys += ("\n\n【记忆库自动检索（来源：本地 SQLite，非模型编造）】"
                        + "；".join("%s：%s" % (i["title"], i["content"][:60]) for i in items))
        except Exception:
            pass
        msgs = [{"role": "system", "content": sys}] + user_msgs[-12:]
        steps, rounds, answer = [], 0, ""
        t0 = time.time()
        try:
            while rounds < AGENT_MAX_ROUNDS:
                rounds += 1
                msg = call_llm_json(msgs, tools=TOOL_SPECS)
                calls = msg.get("tool_calls") or []
                if not calls:
                    answer = str(msg.get("content") or "")
                    break
                msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
                for c in calls:
                    fn = c.get("function") or {}
                    name = str(fn.get("name") or "?")
                    res = run_tool(name, fn.get("arguments"))
                    steps.append({"tool": name, "args": str(fn.get("arguments") or ""),
                                  "ok": res["ok"], "ms": res["ms"],
                                  "result": res.get("data") if res["ok"] else res.get("error")})
                    payload_str = json.dumps(res.get("data") if res["ok"] else {"error": res.get("error")},
                                             ensure_ascii=False)
                    msgs.append({"role": "tool", "tool_call_id": str(c.get("id") or ""),
                                 "content": payload_str[:3000]})
            if not answer:
                # 轮数用尽：摘掉工具强制收口（缰绳在代码，模型无权无限调用）
                msgs.append({"role": "user",
                             "content": "（系统提示：工具调用轮数已达上限，请基于已获得的工具结果直接回答，缺数据如实说明。）"})
                msg = call_llm_json(msgs, tools=None)
                answer = str(msg.get("content") or "")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            ST.log(False, "agent", "HTTP %s" % e.code, (time.time() - t0) * 1000)
            return self.json_response(e.code, {"error": human_error(e.code, detail)})
        except Exception as e:
            ST.log(False, "agent", str(e)[:120], (time.time() - t0) * 1000)
            return self.json_response(502, {"error": "Agent 上游调用失败：%s" % str(e)[:160]})
        ST.log(True, "agent", "%s · %d 轮 %d 步" % (llm.get("model", ""), rounds, len(steps)),
               (time.time() - t0) * 1000)
        return self.json_response(200, {"answer": answer, "steps": steps,
                                        "rounds": rounds, "model": llm.get("model", "")})

    def proxy_ensemble(self, payload):
        """真·多智能体编排：4 次角色化真模型调用，上下文逐棒交接。"""
        llm = ST.cfg.get("llm", {})
        if not llm.get("key") or not llm.get("url"):
            return self.json_response(503, {
                "error": "服务端未配置模型 Key：真·多智能体需要真模型（config.json 填 llm.key 后重启）。"})
        topic = str(payload.get("topic") or "").strip()[:120]
        if not topic:
            return self.json_response(400, {"error": "topic 不能为空"})
        t0 = time.time()
        steps = []
        ctx = "【本轮选题】" + topic
        try:
            for rid, name, sys in ENSEMBLE_ROLES:
                t1 = time.time()
                msg = call_llm_json([{"role": "system", "content": sys},
                                     {"role": "user", "content": ctx}], max_tokens=600)
                text = str(msg.get("content") or "").strip()
                if not text:
                    raise RuntimeError("%s 返回空内容" % name)
                steps.append({"id": rid, "agent": name, "text": text,
                              "ms": round((time.time() - t1) * 1000),
                              "context_chars": len(ctx)})
                ctx += "\n\n【%s 的产出】%s" % (name, text[:800])
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            ST.log(False, "ensemble", "HTTP %s" % e.code, (time.time() - t0) * 1000)
            return self.json_response(e.code, {"error": human_error(e.code, detail)})
        except Exception as e:
            ST.log(False, "ensemble", str(e)[:120], (time.time() - t0) * 1000)
            return self.json_response(502, {"error": "多智能体编排中断：%s" % str(e)[:160]})
        # 结束闸门：判定由代码解析，模型产出的文字不直接当结论
        verdict = "通过" if "判定：通过" in steps[-1]["text"] else "需修改"
        ST.log(True, "ensemble", "%s · %d 次真实调用 · 判定 %s" % (
            llm.get("model", ""), len(steps), verdict), (time.time() - t0) * 1000)
        return self.json_response(200, {"steps": steps, "verdict": verdict,
                                        "model": llm.get("model", ""),
                                        "total_ms": round((time.time() - t0) * 1000),
                                        "real": True})

    def proxy_vision(self, payload):
        """照片识别：多模态 OpenAI 兼容调用（image_url base64），留痕 kind=vision。"""
        llm = ST.cfg.get("llm", {})
        if not llm.get("key") or not llm.get("url"):
            return self.json_response(503, {
                "error": "服务端未配置模型 Key：照片识别需要多模态模型（config.json 填 llm.key 后重启）。"})
        image = str(payload.get("image") or "")
        question = str(payload.get("question") or "").strip()[:400] or "这张图里有什么？用知乎风格的口吻点评一句。"
        if not image.startswith("data:image/") or ";base64," not in image:
            return self.json_response(400, {"error": "image 须为 data:image/*;base64 的 DataURL"})
        if len(image) > 6_000_000:
            return self.json_response(413, {"error": "图片过大（base64 超 6MB），请压缩后重试"})
        t0 = time.time()
        sys = ("你是「知了」的照片识别智能体。如实描述图片内容，引用图中可见的文字/数字时不编造；"
               "看不清就说看不清。回答简洁中文，最后给一句知乎风格的点评。")
        msgs = [{"role": "system", "content": sys},
                {"role": "user", "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": image}}]}]
        try:
            msg = call_llm_json(msgs, temperature=0.4, max_tokens=800)
            answer = str(msg.get("content") or "").strip()
            if not answer:
                raise RuntimeError("模型返回空内容（若模型不支持视觉输入，请在 config.json 换多模态模型）")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            ST.log(False, "vision", "HTTP %s" % e.code, (time.time() - t0) * 1000)
            return self.json_response(e.code, {"error": human_error(e.code, detail)})
        except Exception as e:
            ST.log(False, "vision", str(e)[:120], (time.time() - t0) * 1000)
            return self.json_response(502, {"error": "照片识别上游调用失败：%s" % str(e)[:160]})
        ST.log(True, "vision", "%s · %d 字回答" % (llm.get("model", ""), len(answer)),
               (time.time() - t0) * 1000)
        return self.json_response(200, {"answer": answer, "real": True,
                                        "model": llm.get("model", ""),
                                        "ms": round((time.time() - t0) * 1000)})

    def do_DELETE(self):
        path = self.path.split("?")[0]
        if path == "/api/plan":
            from urllib.parse import parse_qs, urlparse
            pid = 0
            if "?" in self.path:
                qs = parse_qs(urlparse(self.path).query)
                try:
                    pid = int((qs.get("id") or ["0"])[0])
                except ValueError:
                    pid = 0
            if pid <= 0:
                return self.json_response(400, {"error": "缺少 ?id="})
            ok = PLANDB.delete(pid)
            return self.json_response(200, {"ok": bool(ok), "count": len(PLANDB.list())})
        if path == "/api/automation":
            jid = 0
            if "?" in self.path:
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                try:
                    jid = int((qs.get("id") or ["0"])[0])
                except ValueError:
                    jid = 0
            if jid <= 0:
                return self.json_response(400, {"error": "缺少 ?id="})
            ok = AUTODB.delete(jid)
            return self.json_response(200, {"ok": bool(ok), "total": len(AUTODB.list())})
        if path == "/api/kb":
            doc_id = 0
            if "?" in self.path:
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                try:
                    doc_id = int((qs.get("id") or ["0"])[0])
                except ValueError:
                    doc_id = 0
            if doc_id <= 0:
                return self.json_response(400, {"error": "缺少 ?id="})
            ok = KBDB.delete(doc_id)
            return self.json_response(200, {"ok": bool(ok), "total": KBDB.count()})
        return self.json_response(404, {"error": "not found"})

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()


def main():
    ap = argparse.ArgumentParser(description="知了 · 双智能体服务端")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.quiet:
        os.environ["ZL_QUIET"] = "1"
    if not (WEB / "index.html").exists():
        print("[error] 缺少 web/index.html", file=sys.stderr)
        sys.exit(1)
    llm = ST.cfg.get("llm", {})
    ready = bool(llm.get("key") and llm.get("url") and llm.get("model"))
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=auto_scheduler, daemon=True).start()
    print("=" * 62)
    print("  知了 · 双智能体 V%s  |  Python 服务端" % VERSION)
    print("=" * 62)
    print("  地址      http://%s:%d" % (a.host, a.port))
    print("  模型      %s" % ("已托管 " + llm.get("provider", "") + " / " + llm.get("model", "") if ready
                            else "未配置 Key（演示模式；填 config.json 后重启即真跑）"))
    print("  数据源    %s" % fetch_hotlist()["source"])
    print("  记忆库    SQLite · %d 条（/api/kb 增删查，命中自动注入 prompt）" % KBDB.count())
    print("  自动化    SQLite 定时任务 · 20s 巡检 · 暂停/恢复 · 历史留痕（/api/automation + /pause + /run）")
    print("  可验证    /api/stats   健康检查 /api/health")
    print("  停止      Ctrl+C" + " " * 20)
    print("=" * 62, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
        srv.server_close()


if __name__ == "__main__":
    if "--mcp" in sys.argv:
        mcp_stdio_main()
    else:
        main()
