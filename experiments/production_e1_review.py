"""Prepare private masked review packets and provisional E1 task-tree strata."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from random import SystemRandom
import re
import unicodedata
from uuid import uuid4

from wttrsi.seed import build_seed
from wttrsi.templates import classify


TASK_ROOTS = {
    "data-query": "gold", "report-gen": "gold", "schema-edit": "gold", "code-fix": "gold",
    "rubric-judge": "eval", "unit-test": "eval", "compliance": "eval", "retrieval": "eval",
    "triage": "ops", "oncall": "ops", "billing": "ops",
}
TASK_CUES = {
    "data-query": re.compile(r"(?i)\b(?:query|select|filter|aggregate|extract)\b.{0,35}\b(?:data|table|rows|database|sql)\b|查[询数表]|取数|数据查询|跑.{0,10}SQL|汇总.{0,8}(?:数据|行数)"),
    "report-gen": re.compile(r"(?i)(?:生成|制作|整理|编写|更新).{0,24}(?:报表|报告|文档|幻灯片|图表|表格|总结)|\b(?:write|produce|draft|compile|prepare|create)\b.{0,28}\b(?:report|presentation|spreadsheet|document|chart|summary)\b"),
    "schema-edit": re.compile(r"(?i)(?:修改|新增|创建|迁移|删除).{0,15}(?:数据表|表结构|数据列|字段|数据契约|主键)|\b(?:alter table|create table|schema migration|column migration|data contract)\b"),
    "code-fix": re.compile(r"(?i)(?:修复|修改|优化|实现|调试).{0,25}(?:代码|脚本|程序|接口|测试|缺陷|漏洞|bug)|\b(?:fix|patch|debug|test|refactor|implement)\b.{0,26}\b(?:code|script|function|bug|test|api)\b"),
    "rubric-judge": re.compile(r"(?i)(?:按|依据|根据).{0,16}(?:评分标准|量规|评测标准).{0,18}(?:评分|打分|判断)|(?:批改|打分).{0,12}(?:答案|试卷|作业)|\b(?:score|grade|judge|rate)\b.{0,30}\b(?:rubric|answers|response|submission)\b"),
    "unit-test": re.compile(r"(?i)(?:编写|新增|生成|运行|补齐).{0,15}(?:单元测试|集成测试|回归测试|测试用例)|\b(?:write|run|add|generate)\b.{0,26}\b(?:unit tests?|integration tests?|test cases)\b"),
    "compliance": re.compile(r"(?i)(?:检查|审查|核验|评估).{0,18}(?:合规|规范|政策|法规|隐私要求)|\b(?:assess|check|review|audit)\b.{0,25}\b(?:compliance|privacy policy|regulations)\b"),
    "retrieval": re.compile(r"(?i)(?:搜索|搜集|检索|查找|帮我找).{0,15}(?:资料|文献|信息|论文|网页|图片|资源)|(?:联网|上网).{0,8}(?:搜索|查找|查询)|\b(?:search|find|retrieve|look up)\b.{0,30}\b(?:sources?|papers?|public information|references?|websites?)\b"),
    "triage": re.compile(r"(?i)(?:排查|定位|诊断|调查).{0,18}(?:故障|异常|报错|根因|错误|服务不可用)|\b(?:diagnose|triage|investigate)\b.{0,24}\b(?:failure|incident|outage|root cause)\b"),
    "oncall": re.compile(r"(?i)(?:处理|通知|整理|安排).{0,14}(?:告警|值班|工单|应急响应)|\bon[- ]?call\b.{0,24}\b(?:alert|handoff|incident)\b"),
    "billing": re.compile(r"(?i)(?:核对|审核|统计|审计|查询).{0,15}(?:账单|计费|费用|消耗|扣费|成本)|\b(?:audit|reconcile|review|calculate)\b.{0,25}\b(?:billing|costs?|invoice|usage)\b"),
}
VERIFY_CUE = re.compile(r"(?i)并.{0,8}(?:验证|校验|复核|核验|测试)|同时.{0,7}(?:验证|测试)|\band\s+(?:verify|validate|test|check)\b")
SENSITIVE_LINE = re.compile(r"(?i)api[_ -]?key|password|passphrase|secret|credential|access[_ -]?token|authorization|cookie|BEGIN.{0,20}PRIVATE KEY|密码|口令|私钥|密钥|身份证|银行卡|病历|患者信息")
MASKS = (
    (re.compile(r"(?is)```.*?(?:```|$)"), "[代码段已隐去]"),
    (re.compile(r"(?i)(?:https?|ssh|s3|file)://[^\s<>，；。]+"), "[链接已隐去]"),
    (re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"), "[邮箱已隐去]"),
    (re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?!\d)"), "[网络地址已隐去]"),
    (re.compile(r"(?<!\d)(?:\+?86[- ]?)?(?:1[3-9]\d{9}|0\d{2,3}[- ]?\d{7,8})(?!\d)"), "[联系方式已隐去]"),
    (re.compile(r"(?i)(?<!\w)(?:~?/|[A-Z]:\\)[^\s<>，；。]+"), "[路径已隐去]"),
    (re.compile(r"(?i)\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b|\b[0-9a-f]{20,}\b"), "[标识已隐去]"),
    (re.compile(r"\b[A-Za-z0-9_+/=-]{28,}\b|(?<!\d)\d{8,}(?!\d)"), "[长标识已隐去]"),
    (re.compile(r"(?i)\b(?:gpt|claude|gemini|qwen|deepseek|llama|kimi|doubao|chatgpt)[-_.:/A-Za-z0-9]{0,60}\b|通义千问|豆包|文心一言"), "[模型名称已隐去]"),
    (re.compile(r"(?:姓名|联系人|收件人|账号|用户姓名)\s*[：:]\s*[^\s,，。；]{2,25}"), "[个人标识已隐去]"),
)
ACTION_GROUPS = {
    "查询": re.compile(r"(?i)(sql|query|search|lookup|trino|retriev|read|fetch)"),
    "生成": re.compile(r"(?i)(write|render|create|image|slides|generate|export)"),
    "编辑": re.compile(r"(?i)(edit|patch|update|apply|replace)"),
    "执行": re.compile(r"(?i)(exec|shell|terminal|run|browser|script)"),
}
RUBRIC = (
    "评审目标是否完成、约束是否遵守、给出的产物是否有可核验依据。"
    "1 分为目标基本未完成或关键准则失败，2 分为重大返工，3 分为部分完成，"
    "4 分为主要目标完成且存在局部问题，5 分为目标与关键准则均满足并有证据。"
    "脱敏或缺失导致证据不足时，在 evidence_status 记录 insufficient，分数留空。"
)


def unwrap(value):
    return json.loads(value) if isinstance(value, str) else value


def texts(turn):
    content = turn.get("content")
    result = [content] if isinstance(content, str) and content.strip() else []
    for part in turn.get("parts") or []:
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("content"), str):
            result.append(part["content"])
    return result


def mask(text, limit):
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in {"Cc", "Cf"})
    text = "\n".join("[敏感段已隐去]" if SENSITIVE_LINE.search(line) else line for line in text.splitlines())
    for pattern, replacement in MASKS:
        text = pattern.sub(replacement, text)
    text = text.strip()
    if len(text) > limit:
        return text[:limit] + " [后续片段待评测侧复核]"
    return text


def strata(objective):
    tasks = tuple(task for task, pattern in TASK_CUES.items() if pattern.search(objective))
    roots = {TASK_ROOTS[task] for task in tasks}
    if not tasks:
        return "unresolved", []
    if len(roots) != 1:
        return "cross_root_review", []
    root = next(iter(roots))
    if len(tasks) > 1:
        return "C", [f"{root}/{task}/b0/s0/l" for task in tasks]
    task = f"{root}/{tasks[0]}/b0"
    if VERIFY_CUE.search(objective):
        return "J", [f"{task}/s0/l", f"{task}/s1/l"]
    return "S", [f"{task}/s0/l"]


def presentation(record):
    wrapper = unwrap(record["messages"])
    turns = [*unwrap(wrapper["input"]), *unwrap(wrapper["output"])]
    user = "\n".join(text for t in turns if isinstance(t, dict) and t.get("role") == "user" for text in texts(t))
    assistant = [text for t in turns if isinstance(t, dict) and t.get("role") == "assistant" for text in texts(t)]
    actions = Counter()
    for turn in turns:
        if not isinstance(turn, dict) or turn.get("role") != "assistant":
            continue
        for part in turn.get("parts") or []:
            if not isinstance(part, dict) or part.get("type") != "tool_call":
                continue
            name = part.get("name", "")
            label = next((label for label, pattern in ACTION_GROUPS.items()
                          if isinstance(name, str) and pattern.search(name)), "其他")
            actions[label] += 1
    kind, leaves = strata(user)
    return kind, leaves, {
        "objective": mask(user, 2000) or "[目标需评测侧复核]",
        "trajectory": "、".join(f"{category} {n} 次" for category, n in sorted(actions.items()))
                      or "[结构化工具动作不可见]",
        "final_artifact": mask(assistant[-1], 1600) if assistant else "[最终文本不可见]",
    }


def write_json(path, value):
    with path.open("x", encoding="utf-8") as fd:
        json.dump(value, fd, ensure_ascii=False, sort_keys=True, indent=2)
        fd.write("\n")


def spreadsheet_text(text):
    if text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def review_status(mapping, reviewed):
    """Check reviewed task mappings and report the deficit in each stratum."""
    members = {row["blind_sample_id"]: row["split"] for row in mapping}
    if len(members) != len(mapping) or set(members.values()) != {"calibration", "test"}:
        raise ValueError("invalid pre-candidate split map")

    tree = build_seed()
    valid_leaves = set(tree.leaves())
    by_type = {split: Counter() for split in ("calibration", "test")}
    excluded = Counter()
    seen = set()
    for line, row in enumerate(reviewed, 2):
        sample = row["blind_sample_id"]
        if sample not in members or sample in seen:
            raise ValueError(f"unknown or duplicate blind ID on review line {line}")
        seen.add(sample)
        split = members[sample]
        decision = row["eligibility"].strip()
        quality = row["evidence_quality"].strip()
        leaves = row["confirmed_leaf_ids"].split()
        if not decision and not quality and not leaves:
            continue
        if decision == "exclude" and quality in {"sufficient", "insufficient"}:
            excluded[split] += 1
            continue
        if decision != "include" or quality != "sufficient":
            raise ValueError(f"incomplete review decision on line {line}")
        if not leaves or len(set(leaves)) != len(leaves) or not set(leaves) <= valid_leaves:
            raise ValueError(f"invalid confirmed T0 leaves on review line {line}")
        try:
            kind = classify(tree, leaves)
        except ValueError as error:
            raise ValueError(f"invalid task composition on review line {line}: {error}") from error
        by_type[split][kind] += 1

    sizes = Counter(members.values())
    result = {}
    for split, target in (("calibration", 500), ("test", 2000)):
        counts = {kind: by_type[split][kind] for kind in ("S", "J", "C")}
        # Any of the three strata may take the remainder.
        balanced_fill = sum(min(value, target // 3) for value in counts.values())
        balanced_fill += min(target % 3, sum(value > target // 3 for value in counts.values()))
        result[split] = {
            "confirmed": counts,
            "excluded": excluded[split],
            "pending": sizes[split] - sum(counts.values()) - excluded[split],
            "additional_eligible_cases_for_balanced_queue": target - balanced_fill,
        }
    return result


def assemble(source, roster_hash, main_hash, reserve_hash, output):
    os.umask(0o077)
    source = Path(source)
    output = Path(output)
    roster = source / "e1-preannotation-technical-roster.csv"
    if sha256(roster.read_bytes()).hexdigest() != roster_hash:
        raise ValueError("candidate roster digest mismatch")
    with roster.open(encoding="ascii") as fd:
        members = {r["private_gold_id"]: r for r in csv.DictReader(fd)}
    if Counter(r["provisional_split"] for r in members.values()) != {"calibration": 500, "test": 2000}:
        raise ValueError("expected 500/2000 pinned candidates")
    output.mkdir(mode=0o700)
    evaluator = output / "evaluator"
    evaluator.mkdir(mode=0o700)
    by_type = {"calibration": Counter(), "test": Counter()}
    packets, mapping = [], []
    for label, digest in (("initial", main_hash), ("reserve", reserve_hash)):
        suffix = "" if label == "initial" else "-reserve"
        hash_ = sha256()
        with gzip.open(source / f"e1-triage{suffix}-payload.private.jsonl.gz", "rb") as fd:
            for line in fd:
                hash_.update(line)
                record = json.loads(line)
                member = members.get(record["record_id"])
                if member is None or member["archive_source"] != label:
                    continue
                blind_id = uuid4().hex
                kind, leaves, content = presentation(record)
                packets.append({"blind_sample_id": blind_id, "rubric_version": "production-v2-review-draft",
                                "criteria": RUBRIC, **content})
                mapping.append({"blind_sample_id": blind_id, "source": record["record_id"],
                                "group": member["component"], "split": member["provisional_split"],
                                "provisional_type": kind, "provisional_leaves": leaves})
                by_type[member["provisional_split"]][kind] += 1
        if hash_.hexdigest() != digest:
            raise ValueError("candidate payload digest mismatch")
    if len(packets) != 2500 or len({r["source"] for r in mapping}) != 2500:
        raise ValueError("candidate packet membership differs")
    write_json(evaluator / "mapping-and-strata.json", mapping)
    # Task alignment reviewers see the masked objective without assistant output.
    with (evaluator / "task-mapping-review.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("blind_sample_id", "masked_objective", "proposed_leaf_ids",
                         "confirmed_leaf_ids", "eligibility", "evidence_quality"))
        writer.writerows((item["blind_sample_id"], spreadsheet_text(packet["objective"]),
                          " ".join(item["provisional_leaves"]), "", "", "")
                         for item, packet in zip(mapping, packets))
    artifacts = {}
    for number in (1, 2, 3):
        label = f"rater-{number}"
        dest = output / label
        dest.mkdir(mode=0o700)
        assigned = packets.copy()
        SystemRandom().shuffle(assigned)
        q, f = dest / "review.jsonl", dest / "ratings.csv"
        with q.open("x", encoding="utf-8") as out:
            for row in assigned:
                out.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        with f.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(("blind_sample_id", "rater_id", "score_1_5", "rubric_version",
                             "evidence_status", "evidence_reference"))
            writer.writerows((row["blind_sample_id"], label, "", row["rubric_version"], "", "") for row in assigned)
        artifacts[label] = {item.name: sha256(item.read_bytes()).hexdigest() for item in (q, f)}
    result = {
        "kind": "production_e1_2500_private_review_packet_draft",
        "is_final_blind_queue": False, "is_deployment_result": False,
        "rows_per_packet": 2500, "rater_count": 3, "blank_rating_rows": 7500,
        "provisional_strata": by_type, "packet_sha256": artifacts,
        "masking_scope": "automatic screening for private evaluator-side quality review",
        "group_split_mapping_on_evaluation_side_only": True,
    }
    write_json(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Check independently reviewed E1 task mappings.")
    parser.add_argument("mapping", type=Path)
    parser.add_argument("review_csv", type=Path)
    args = parser.parse_args()
    with args.review_csv.open(encoding="utf-8-sig", newline="") as f:
        report = review_status(json.loads(args.mapping.read_text(encoding="utf-8")), csv.DictReader(f))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
