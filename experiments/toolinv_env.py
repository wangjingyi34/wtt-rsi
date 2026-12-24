"""Pure-Python open-ended tool-inventory environment v3 (priority-budget allocation).

No torch / model dependencies so the oracle and grader are unit-testable anywhere.
Frozen protocol `toolinv-v3-prio-budget`:
  * Only tag=ORDER rows belong to the order (tag=CATALOGUE_ONLY must never be allocated).
  * check_stock returns {id, sku, stock, in_transit, reserved} for queried ids only;
    allocation must use `stock` only (in_transit and reserved are non-allocatable distractors).
  * A shared integer SHIPMENT_BUDGET B binds on multi-leaf episodes (non-binding on single-leaf S).
  * Deterministic priority-fill rule: sort ORDER ids by (prio ascending, numeric part of id ascending);
    sequentially allocate q = min(requested, stock, R), R <- R - q. Output exact SKU and q for each ORDER id.
"""
import hashlib, json, random

RULE_TEXT = (
    "Warehouse order fulfillment with a shared shipment budget. "
    "Only tag=ORDER rows belong to the customer order; never allocate tag=CATALOGUE_ONLY rows. "
    "Availability is the `stock` field returned by check_stock ONLY: never use in_transit or reserved. "
    "Allocation rule (priority-budget fill): sort all tag=ORDER lines by prio ascending (prio=1 before 2 before 3), "
    "ties broken by smaller integer inside the id (e.g. I2 before I10). Start with remaining budget R equal to "
    "SHIPMENT_BUDGET. In that sorted order, allocate q = min(requested, stock, R) to each line and then set R = R - q. "
    "Every tag=ORDER line must appear in the final allocations with its exact manifest sku and integer quantity q "
    "(q may be 0 when the budget is exhausted). Output ONE JSON object only, nothing after the closing brace."
)


def _id_num(iid):
    return int(str(iid)[1:])


def priority_order(ep):
    ids = list(ep["order_ids"])
    return sorted(ids, key=lambda iid: (ep["db"][iid]["prio"], _id_num(iid)))


def oracle_allocation(ep):
    R = ep["budget"]
    alloc = {}
    for iid in priority_order(ep):
        d = ep["db"][iid]
        q = min(d["requested"], d["stock"], R)
        q = max(0, int(q))
        alloc[iid] = q
        R -= q
    return alloc


def build_episode(row, variant_seed=11, leaves_override=None, extra_distractors=3, cap_ratio=None):
    """Deterministic open-ended tool-inventory instance from an inventory-v1 row.

    If cap_ratio is None, draw a fixed ratio in [0.45, 0.80] deterministically from
    (group_id, leaves_list, variant_seed) for multi-leaf episodes; single-leaf episodes
    get a non-binding budget.
    """
    leaves_list = sorted(leaves_override if leaves_override is not None else row["leaves"])
    items = row["input"]["items"]
    n = len(leaves_list)
    total = n + extra_distractors
    key = f"toolinv3:{row['group_id']}:{','.join(leaves_list)}:{variant_seed}"
    rng_id = random.Random(key + ":ids")
    perm = list(range(1, total + 1))
    rng_id.shuffle(perm)
    order_indices = sorted(perm[:n])
    catalogue_indices = sorted(perm[n:])
    order_ids = [f"I{i}" for i in order_indices]
    db = {}
    for leaf, iid in zip(leaves_list, order_ids):
        it = items[leaf]
        rng = random.Random(f"{key}:{leaf}:item")
        req = int(it["requested"])
        if rng.random() < 0.65 and req >= 2:
            stock = rng.randint(1, req - 1)
        else:
            stock = rng.randint(req, req + 6)
        prio = rng.randint(1, 3) if n > 1 else 1
        db[iid] = {"id": iid, "sku": it["sku"], "requested": req, "stock": stock,
                   "in_transit": rng.randint(req + 4, req + 25), "reserved": rng.randint(1, 5),
                   "prio": prio, "leaf": leaf, "tag": "ORDER"}
    rng_cat = random.Random(key + ":cat")
    for idx in catalogue_indices:
        iid = f"I{idx}"
        base_sku = items[leaves_list[idx % n]]["sku"]
        sku = base_sku[:-1] + str((int(base_sku[-1]) + idx + 3) % 10) if base_sku[-1].isdigit() else base_sku + f"-c{idx}"
        req = rng_cat.randint(3, 20)
        db[iid] = {"id": iid, "sku": sku, "requested": req, "stock": rng_cat.randint(1, 22),
                   "in_transit": rng_cat.randint(4, 20), "reserved": rng_cat.randint(1, 5),
                   "prio": 1, "leaf": None, "tag": "CATALOGUE_ONLY"}

    sum_cap = sum(min(db[iid]["requested"], db[iid]["stock"]) for iid in order_ids)
    if n == 1:
        budget = sum_cap + rng_cat.randint(2, 8)
        used_ratio = None
    else:
        used_ratio = float(cap_ratio) if cap_ratio is not None else rng_cat.uniform(0.45, 0.80)
        budget = max(1, int(round(used_ratio * sum_cap)))
        if budget >= sum_cap:
            budget = max(1, sum_cap - 1)

    lines = [
        RULE_TEXT,
        f"SHIPMENT_BUDGET = {budget} units.",
        "Manifest rows (prio is the line priority; higher priority means smaller prio number):",
    ]
    for iid in sorted(db.keys(), key=_id_num):
        d = db[iid]
        if d["tag"] == "ORDER":
            lines.append(f"- {d['id']} sku={d['sku']} requested={d['requested']} prio={d['prio']} tag={d['tag']}")
        else:
            lines.append(f"- {d['id']} sku={d['sku']} tag={d['tag']}")
    lines += [
        'Turn 1: Reply with ONE JSON line only: {"tool": "check_stock", "ids": [...]} listing every tag=ORDER id exactly once and NO tag=CATALOGUE_ONLY ids.',
        'Turn 2 (after tool reply): Output ONE JSON object only, nothing after the closing brace: {"allocations": [{"id": "...", "sku": "...", "quantity": int}, ...]} covering every tag=ORDER id.',
    ]
    ep = {"id": f"{row['id']}:v{variant_seed}:" + hashlib.sha256(json.dumps(leaves_list).encode()).hexdigest()[:8],
          "row_id": row["id"], "group_id": row["group_id"], "type": row["type"],
          "leaves": leaves_list, "order_ids": order_ids, "db": db, "budget": budget,
          "cap_ratio": used_ratio, "prompt": "\n".join(lines), "variant_seed": variant_seed,
          "env_version": "toolinv-v3-prio-budget"}
    ep["oracle"] = oracle_allocation(ep)
    return ep


def tool_response(ep, a1_text):
    j1 = extract_json(a1_text)
    raw_ids = j1.get("ids") if isinstance(j1, dict) and isinstance(j1.get("ids"), list) else []
    ids, seen = [], set()
    for x in raw_ids:
        s = str(x)
        if s in ep["db"] and s not in seen:
            seen.add(s)
            ids.append(s)
    tool_valid = bool(isinstance(j1, dict) and j1.get("tool") == "check_stock" and isinstance(j1.get("ids"), list))
    exact_ids = bool(tool_valid and len(raw_ids) == len(ids) and set(ids) == set(ep["order_ids"]))
    records = []
    for iid in ids:
        d = ep["db"][iid]
        records.append({"id": d["id"], "sku": d["sku"], "stock": d["stock"],
                        "in_transit": d["in_transit"], "reserved": d["reserved"]})
    tresp = "<tool_response>" + json.dumps(records) + "</tool_response>"
    msg2 = (tresp + "\nTurn 2: Output ONE JSON object only, nothing after the closing brace: "
            '{"allocations": [{"id": "...", "sku": "...", "quantity": int}, ...]} for every tag=ORDER id under SHIPMENT_BUDGET = '
            + str(ep["budget"]) + ".")
    return msg2, ids, exact_ids


def grade_turn2(ep, a1_text, a2_text, ids_queried):
    j2 = extract_json(a2_text)
    alloc = {}
    raw_n = 0
    if isinstance(j2, dict) and isinstance(j2.get("allocations"), list):
        raw_n = len(j2["allocations"])
        for entry in j2["allocations"]:
            if isinstance(entry, dict) and "id" in entry:
                iid = str(entry["id"])
                try:
                    q = entry.get("quantity")
                    q = int(q) if isinstance(q, (int, float, str)) and str(q).strip().lstrip("-").isdigit() else None
                except Exception:
                    q = None
                alloc[iid] = (str(entry.get("sku")), q)
    per_leaf, seg_texts, g_list, exact_list, qty_le_stock = {}, {}, [], [], {}
    oracle = ep["oracle"]
    for iid in ep["order_ids"]:
        d = ep["db"][iid]
        got = alloc.get(iid)
        got_sku, got_q = (got[0], got[1]) if got else ("<MISSING>", None)
        target_q = oracle[iid]
        sku_ok = int(got_sku == d["sku"])
        qty_ok = int(got_q is not None and got_q == target_q)
        item_exact = int(sku_ok and qty_ok)
        g = 0.5 * sku_ok + 0.5 * qty_ok
        qle = int(got_q is not None and 0 <= got_q <= d["stock"])
        qty_le_stock[iid] = qle
        g_list.append(g)
        exact_list.append(item_exact)
        per_leaf[d["leaf"]] = {"g": g, "exact": item_exact, "sku_ok": sku_ok, "qty_ok": qty_ok,
                               "target_q": target_q, "got_q": got_q, "got_sku": got_sku, "iid": iid, "qty_le_stock": qle}
        tinfo = (f"stock={d['stock']} in_transit={d['in_transit']} reserved={d['reserved']}" if iid in ids_queried
                 else "NOT QUERIED in check_stock (no stock record returned)")
        seg_texts[d["leaf"]] = (f"Order {iid} sku={d['sku']} requested={d['requested']} prio={d['prio']} "
                                f"shipment_budget={ep['budget']}. Tool observation: {tinfo}. "
                                f"Proposed allocation: {got_sku} quantity={got_q}.")
    exact_all = int(all(exact_list) and raw_n == len(ep["order_ids"]) and set(alloc.keys()) == set(ep["order_ids"]))
    tool_ok = int(exact_ids_helper(ep, ids_queried, a1_text))
    return {"exact": exact_all, "per_item_exact": exact_list, "g_list": g_list, "tool_use": tool_ok,
            "per_leaf": per_leaf, "seg_texts": seg_texts, "alloc": {k: list(v) for k, v in alloc.items()},
            "qty_le_stock": qty_le_stock, "item_exact_rate": sum(exact_list) / max(1, len(exact_list))}


def exact_ids_helper(ep, ids_queried, a1_text):
    j1 = extract_json(a1_text)
    if not isinstance(j1, dict) or j1.get("tool") != "check_stock" or not isinstance(j1.get("ids"), list):
        return False
    raw = [str(x) for x in j1["ids"]]
    return len(raw) == len(ep["order_ids"]) and set(raw) == set(ep["order_ids"])


def extract_json(text):
    for m in __import__("re").finditer(r"\{", text or ""):
        start = m.start()
        depth = 0
        in_str = False
        esc = False
        for j in range(start, min(len(text), start + 6000)):
            ch = text[j]
            if in_str:
                if esc: esc = False
                elif ch == "\\": esc = True
                elif ch == '"': in_str = False
            else:
                if ch == '"': in_str = True
                elif ch == "{": depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:j + 1])
                        except Exception:
                            break
    return None


def gold_turn1_text(ep):
    return json.dumps({"tool": "check_stock", "ids": list(ep["order_ids"])})


def gold_turn2_text(ep):
    alloc = [{"id": iid, "sku": ep["db"][iid]["sku"], "quantity": ep["oracle"][iid]}
             for iid in sorted(ep["order_ids"], key=_id_num)]
    return json.dumps({"allocations": alloc})


def constituent_episode(ep, leaf):
    """Single-leaf constituent task in the same item state (sku, requested, stock, id, prio).

    As in the S suite, a standalone single-leaf task has a non-binding budget cap
    (budget = max(parent_budget, stock)) so that it measures single-line stock-capped
    allocation rather than cross-line budget contention. Oracle and prompt budget match.
    """
    iid = next(k for k in ep["order_ids"] if ep["db"][k]["leaf"] == leaf)
    src = ep["db"][iid]
    # keep original iid (non-contiguous already or re-indexed); add 2 catalogue rows to keep prompt format realistic
    ids = [iid]
    nums = [int(iid[1:])]
    extra_n = 2
    cand = 1
    cat_ids = []
    while len(cat_ids) < extra_n:
        if cand not in nums and f"I{cand}" not in (iid,):
            cid = f"I{cand + 100}" if f"I{cand + 100}" != iid else f"I{cand + 200}"
            # ensure unique vs iid
            if cid != iid and cid not in cat_ids:
                cat_ids.append(cid)
        cand += 1
    db = {}
    d = dict(src)
    d["tag"] = "ORDER"
    db[iid] = d
    for j, cid in enumerate(cat_ids):
        base_sku = src["sku"]
        sku = base_sku[:-1] + str((int(base_sku[-1]) + j + 3) % 10)
        db[cid] = {"id": cid, "sku": sku, "requested": 5, "stock": 9,
                   "in_transit": 8, "reserved": 2, "prio": 1, "leaf": None, "tag": "CATALOGUE_ONLY"}
    budget = max(ep["budget"], src["stock"])
    lines = [
        RULE_TEXT,
        f"SHIPMENT_BUDGET = {budget} units.",
        "Manifest rows (prio is the line priority; higher priority means smaller prio number):",
    ]
    for k in sorted(db.keys(), key=_id_num):
        r = db[k]
        if r["tag"] == "ORDER":
            lines.append(f"- {r['id']} sku={r['sku']} requested={r['requested']} prio={r['prio']} tag={r['tag']}")
        else:
            lines.append(f"- {r['id']} sku={r['sku']} tag={r['tag']}")
    lines += [
        'Turn 1: Reply with ONE JSON line only: {"tool": "check_stock", "ids": [...]} listing every tag=ORDER id exactly once and NO tag=CATALOGUE_ONLY ids.',
        'Turn 2 (after tool reply): Output ONE JSON object only, nothing after the closing brace: {"allocations": [{"id": "...", "sku": "...", "quantity": int}, ...]} covering every tag=ORDER id.',
    ]
    sub = {"id": ep["id"] + f":const:{leaf}", "row_id": ep["row_id"], "group_id": ep["group_id"], "type": "S",
           "parent_c_id": ep["id"] if ep["type"] == "C" else None, "leaves": [leaf], "order_ids": [iid], "db": db,
           "budget": budget, "cap_ratio": ep["cap_ratio"], "prompt": "\n".join(lines), "variant_seed": ep["variant_seed"],
           "env_version": ep["env_version"]}
    sub["oracle"] = oracle_allocation(sub)
    return sub
