"""VideoKB CLI: add / process / ask / search / export / status / serve."""
from __future__ import annotations

import argparse
import sys
from contextlib import closing

from . import __version__, config
from .db import connect


def _fmt_t(seconds: float) -> str:
    s = int(seconds or 0)
    return f"{s // 60:02d}:{s % 60:02d}"


def cmd_add(args) -> None:
    from . import ingest
    ids = ingest.add(args.target, title=args.title or "")
    if not ids:
        print("没有新增（已存在重复项）")
        return
    for wid in ids:
        ingest.process(wid, strategy=args.strategy)


def cmd_process(args) -> None:
    from . import ingest
    ingest.process(args.work_id, strategy=args.strategy)


def cmd_ask(args) -> None:
    from . import retrieve
    r = retrieve.ask(
        args.question,
        top_k=args.top_k,
        use_vector=not args.no_vector,
        use_lexical=not args.no_lexical,
    )
    if r["answer"]:
        print(f"\n{r['answer']}\n")
    print("来源：")
    for h in r["hits"]:
        print(f"  [{h['score']:5.2f}] {h['title']} @ {_fmt_t(h['start_s'])}")
        print(f"          {h['text'][:100]}...")


def cmd_search_only(args) -> None:
    from . import retrieve
    for h in retrieve.search(
        args.query,
        top_k=args.top_k,
        use_vector=not args.no_vector,
        use_lexical=not args.no_lexical,
    ):
        print(f"[{h['score']:5.2f}] {h['title']} @ {_fmt_t(h['start_s'])}\n  {h['text'][:120]}")


def cmd_export(args) -> None:
    from .export_obsidian import export_vault
    out_dir = args.out or config.load_settings()["export_dir"]
    res = export_vault(
        out_dir,
        work_id=args.work_id,
        link_mode=args.link_mode,
        incremental=not args.no_incremental,
        generate_moc=not args.no_moc,
        local_base_url=args.local_base_url,
    )
    print(
        f"导出完成：新增/更新 {res['written']} 篇，跳过未变更 {res['skipped']} 篇，"
        f"MOC {len(res['moc_files'])} 份 -> {res['out_dir']}"
    )
    for n in res["paths"]:
        print(f"  {n}")


def cmd_serve(args) -> None:
    from . import server
    server.main(host=args.host, port=args.port, open_browser=not args.no_browser)


def cmd_mcp(args) -> None:
    from . import mcp_server
    mcp_server.run_mcp_server(
        transport=args.transport,
        host=args.host,
        port=args.port,
    )


def _strategy_choices():
    from .chunking import STRATEGIES
    return list(STRATEGIES)


def cmd_status(_args) -> None:
    with closing(connect()) as conn:
        rows = conn.execute(
            "SELECT id, status, title, duration_s, error FROM works ORDER BY id"
        ).fetchall()
        if not rows:
            print("库为空，先 add 视频")
            return
        print(f"{'ID':>4}  {'状态':<12} {'时长':>6}  标题")
        for r in rows:
            flag = f"  ! {r['error'][:60]}" if r["error"] else ""
            print(f"{r['id']:>4}  {r['status']:<12} {_fmt_t(r['duration_s']):>6}  {r['title'][:50]}{flag}")
        n_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        n_kf = conn.execute("SELECT COUNT(*) FROM keyframes").fetchone()[0]
        print(f"\n共 {len(rows)} 个作品，{n_chunks} 个知识块，{n_kf} 个关键帧")


def main() -> None:
    from .logging_setup import setup_logging
    setup_logging()
    ap = argparse.ArgumentParser(prog="videokb", description="视频知识库")
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("add", help="导入并处理视频（文件/目录/直链）")
    p.add_argument("target")
    p.add_argument("--title", default="")
    p.add_argument("--strategy", default="full", choices=_strategy_choices())
    p.set_defaults(fn=cmd_add)

    p = sub.add_parser("process", help="处理已导入的 work（含 error 恢复）")
    p.add_argument("work_id", type=int)
    p.add_argument("--strategy", default="full", choices=_strategy_choices())
    p.set_defaults(fn=cmd_process)

    p = sub.add_parser("ask", help="带来源问答")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--no-vector", action="store_true")
    p.add_argument("--no-lexical", action="store_true")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("search", help="只检索不生成回答（消融实验用）")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--no-vector", action="store_true")
    p.add_argument("--no-lexical", action="store_true")
    p.set_defaults(fn=cmd_search_only)

    p = sub.add_parser("export", help="导出 Obsidian 笔记")
    p.add_argument("--out", default=None, help="输出目录（默认使用配置中的 export_dir）")
    p.add_argument("--work-id", type=int, default=None)
    p.add_argument(
        "--link-mode",
        default="external",
        choices=["external", "local", "plain"],
        help="时间戳链接模式: external / local / plain",
    )
    p.add_argument(
        "--local-base-url",
        default="http://127.0.0.1:8765",
        help="local 链接模式的基础 URL（默认 http://127.0.0.1:8765）",
    )
    p.add_argument("--no-incremental", action="store_true", help="禁用增量跳过，强制全量覆写")
    p.add_argument("--no-moc", action="store_true", help="不生成总目录与标签 MOC 页")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("serve", help="启动本地 Web 服务")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("mcp", help="启动原生 MCP Server（stdio / streamable-http）")
    p.add_argument("--transport", default="stdio", help="传输方式: stdio 或 streamable-http")
    p.add_argument("--host", default="127.0.0.1", help="HTTP 监听地址（默认 127.0.0.1）")
    p.add_argument("--port", type=int, default=8766, help="HTTP 监听端口（默认 8766）")
    p.set_defaults(fn=cmd_mcp)

    sub.add_parser("status", help="查看库状态").set_defaults(fn=cmd_status)

    args = ap.parse_args()
    try:
        args.fn(args)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
