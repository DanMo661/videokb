"""B站语料采集：按领域搜索热门短视频并提交 VideoKB 队列。

用法:
  python eval/harvest_bilibili.py --dry        # 只看会选哪些，不提交
  python eval/harvest_bilibili.py              # 搜索并提交
  python eval/harvest_bilibili.py --per-domain 4
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import uuid
from contextlib import closing
from pathlib import Path

import httpx

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from videokb import config, db

SERVER = "http://127.0.0.1:8765"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://www.bilibili.com/",
}
# 三个语料域（论文评测集按此划分）；B站搜索风控随机吞词（code=0 但 n=0），
# 所以每个域备足关键词，空结果换 buvid3 重试一次
DOMAINS = {
    "科研方法": ["科研方法", "论文写作", "文献综述", "研究生", "保研", "学术写作", "开题报告", "读博"],
    "编程": ["STM32", "Python教程", "C语言", "Git", "单片机", "嵌入式", "编程入门", "Linux教程"],
    "科普": ["物理科普", "人工智能", "心理学", "天文学", "经济学", "生物科普", "历史科普", "数学"],
}
DUR_MIN, DUR_MAX = 180, 720   # 3-12 分钟：口播知识区甜区，处理也快
SKIP_RE = re.compile(r"实况|剪辑|混剪|动画|漫画|电视剧|电影|开箱|测评| vlog |盘点|鉴定|有感|打脸|反应视频", re.IGNORECASE)


def dur_seconds(raw) -> int:
    parts = [int(x) for x in str(raw).split(":")]
    return parts[-1] + parts[-2] * 60 + (parts[-3] * 3600 if len(parts) > 2 else 0)


def clean_title(raw: str) -> str:
    return re.sub(r"<[^>]+>", "", raw or "").strip()


def search(client: httpx.Client, keyword: str) -> list[dict]:
    r = client.get(
        "https://api.bilibili.com/x/web-interface/wbi/search/type",
        params={"search_type": "video", "keyword": keyword, "order": "click", "page": 1},
        timeout=15,
    )
    j = r.json()
    if j.get("code") != 0:
        raise RuntimeError(f"搜索接口 code={j.get('code')}")
    return j.get("data", {}).get("result") or []


def search_retry(keyword: str) -> list[dict]:
    """空结果大概率是风控抽风，换个 buvid3 再试一次。"""
    with httpx.Client(headers=HEADERS, cookies={"buvid3": uuid.uuid4().hex}) as client:
        rows = search(client, keyword)
    if not rows:
        time.sleep(1.5)
        with httpx.Client(headers=HEADERS, cookies={"buvid3": uuid.uuid4().hex}) as client:
            rows = search(client, keyword)
    return rows


def pick(per_domain: int) -> list[tuple[str, str, str, int]]:
    """返回 [(domain, bvid, title, duration_s)]，跨关键词去重。"""
    picked: list[tuple[str, str, str, int]] = []
    seen: set[str] = set()
    for domain, keywords in DOMAINS.items():
        count = 0
        for kw in keywords:
            if count >= per_domain:
                break
            try:
                rows = search_retry(kw)
            except Exception as e:  # noqa: BLE001
                print(f"[{kw}] 搜索失败: {e}")
                continue
            for v in rows:
                if count >= per_domain:
                    break
                bvid = v.get("bvid") or ""
                title = clean_title(v.get("title"))
                dur = dur_seconds(v.get("duration", 0))
                if not bvid or bvid in seen:
                    continue
                if not (DUR_MIN <= dur <= DUR_MAX):
                    continue
                if SKIP_RE.search(title):
                    continue
                seen.add(bvid)
                picked.append((domain, bvid, title, dur))
                count += 1
            time.sleep(1.0)  # 对搜索接口客气点
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-domain", type=int, default=5)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    picked = pick(args.per_domain)
    if not picked:
        print("没选到任何视频（接口异常或过滤全杀），退出")
        return

    with closing(db.connect(config.get_path("DB_PATH"))) as conn:
        existing = {r[0] for r in conn.execute("SELECT source_ref FROM works")}
    queued = 0
    with httpx.Client(trust_env=False, timeout=15) as local_client:
        for domain, bvid, title, dur in picked:
            url = f"https://www.bilibili.com/video/{bvid}"
            flag = f"[{domain}] {dur // 60}:{dur % 60:02d}"
            if url in existing:
                print(f"跳过（已在库）{flag} {title[:40]}")
                continue
            if args.dry:
                print(f"将提交 {flag} {title[:40]}  {url}")
                continue
            r = local_client.post(SERVER + "/api/submit", json={"text": f"{title} {url}"})
            ok = r.json().get("ok")
            print(f"{'已提交' if ok else '提交失败'} {flag} {title[:40]}")
            queued += bool(ok)
            time.sleep(0.5)
    print(f"\n合计提交 {queued} 个（候选 {len(picked)}）")


if __name__ == "__main__":
    main()
