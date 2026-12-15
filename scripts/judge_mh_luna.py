#!/usr/bin/env python3
"""External judge (gpt-5.6-luna) for free-running A/B multi-round answers (user 2026-10-23).
Per answer: is the prediction correct for the question, given the reference answer (and accepted aliases)?
qa3 answers are three facts joined by "; " -> each fact is judged separately (fact present in the prediction),
reported as per-fact accuracy and all-3-correct.
Robust verdict parsing (strip an echoed VERDICT:, markdown; first yes|no|correct|incorrect|true|false word);
unparsed / errored = None, COUNTED and printed, never scored as no. Also reports the free span matcher.
usage: judge_mh_luna.py <gen.json> [--fixture]"""
import json, os, re, sys, time
import concurrent.futures as cf
MODEL = os.environ.get("JUDGE_MODEL", "gpt-5.6-luna")
QA = """You are grading a short answer to a question.

QUESTION: {q}
REFERENCE ANSWER: {gold}{alias}
PREDICTED ANSWER: {pred}

Say yes only if the predicted answer means the same thing as the reference answer (wording, spelling variants,
abbreviations, extra harmless words are fine). Say no if it names a different entity, number, date or value, if it
is incomplete in a way that changes the answer, or if it is empty or nonsense.
Reply with one word, yes or no.
VERDICT:"""
FACT = """Decide whether ONE required fact is correctly present in a model's answer.
Say yes only if the answer gives the SAME value; wording may differ. Say no if the value differs or is absent.

FACT: {fact}
ANSWER: {pred}
Reply with one word, yes or no.
VERDICT:"""
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def verdict(txt):
    s = re.sub(r"[*_`]", "", (txt or "")).strip().lower()
    s = re.sub(r"^[^a-z]*verdict\s*:?\s*", "", s)
    m = re.search(r"\b(yes|no|incorrect|correct|true|false)\b", s)
    return None if not m else m.group(1) in ("yes", "correct", "true")


def ask(cl, msg, stats):
    for t in range(6):
        try:
            r = cl.chat.completions.create(model=MODEL, max_completion_tokens=256, messages=[{"role": "user", "content": msg}])
            stats["in"] += r.usage.prompt_tokens; stats["out"] += r.usage.completion_tokens
            v = verdict(r.choices[0].message.content)
            if v is None:
                stats["unparsed"] += 1
            return v
        except Exception as e:
            if t == 5:
                stats["errors"] += 1; print(f"⚠️ luna gave up: {type(e).__name__}: {e}", flush=True); return None
            time.sleep(2 ** t)


def main():
    from openai import OpenAI
    cl = OpenAI(api_key=open(os.path.expanduser("~/.openai_key")).read().strip())
    stats = {"in": 0, "out": 0, "unparsed": 0, "errors": 0}
    if "--fixture" in sys.argv:              # 3 obvious yes, 3 obvious no — the judge must get 6/6
        fx = [("Who wrote Hamlet?", "William Shakespeare", "Shakespeare", True),
              ("What year did WWII end?", "1945", "It ended in 1945", True),
              ("Capital of France?", "Paris", "paris", True),
              ("Capital of France?", "Paris", "Lyon", False),
              ("What year did WWII end?", "1945", "1944", False),
              ("Who wrote Hamlet?", "William Shakespeare", "", False)]
        got = [ask(cl, QA.format(q=q, gold=g, alias="", pred=p), stats) for q, g, p, _ in fx]
        ok = sum(g == e for g, (_, _, _, e) in zip(got, fx))
        print(f"FIXTURE {ok}/6 correct  (verdicts {got})  {stats}"); sys.exit(0 if ok == 6 else 1)
    rows = json.load(open(sys.argv[1]))
    jobs = []
    for k, r in enumerate(rows):
        if r["dataset"] == "qa3":
            for f in [x.strip() for x in r["gold"].split(";") if x.strip()]:
                jobs.append((k, "fact", FACT.format(fact=f, pred=r["pred"] or "(empty)"), f))
        else:
            al = [a for a in r.get("aliases", []) if norm(a) != norm(r["gold"])][:8]
            jobs.append((k, "qa", QA.format(q=r["question"], gold=r["gold"], alias=(" (also accepted: " + "; ".join(al) + ")") if al else "",
                                            pred=r["pred"] or "(empty)"), r["gold"]))
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        verd = list(ex.map(lambda j: ask(cl, j[2], stats), jobs))
    per = {}
    for (k, kind, _, g), v in zip(jobs, verd):
        per.setdefault(k, []).append(v)
    out = {}
    for k, r in enumerate(rows):
        vs = per.get(k, [None]); key = f"{r['dataset']} N={r['N']}"
        d = out.setdefault(key, {"n": 0, "correct": 0, "facts": 0, "facts_ok": 0, "none": 0, "span": 0, "kept_all": 0})
        d["n"] += 1
        if any(v is None for v in vs):
            d["none"] += 1
        d["correct"] += int(all(v is True for v in vs)); d["facts"] += len(vs); d["facts_ok"] += sum(v is True for v in vs)
        golds = [r["gold"]] + r.get("aliases", []) if r["dataset"] != "qa3" else [x.strip() for x in r["gold"].split(";")]
        d["span"] += int(all(norm(g) in norm(r["pred"]) for g in golds) if r["dataset"] == "qa3" else any(norm(g) and norm(g) in norm(r["pred"]) for g in golds))
        d["kept_all"] += int(bool(r.get("kept_all")))
        r["luna"] = vs
    for key, d in out.items():
        n = d["n"]
        print(f"LUNA {key:18s} | correct {d['correct']/n:.3f} | per-fact {d['facts_ok']/d['facts']:.3f} | span-match {d['span']/n:.3f} "
              f"| all facts kept by the judge {d['kept_all']/n:.3f} | unjudged {d['none']} of {n}")
    cost = stats["in"] / 1e6 * 0.20 + stats["out"] / 1e6 * 1.20
    print(f"LUNADONE model {MODEL} | tokens in {stats['in']} out {stats['out']} ≈ ${cost:.3f} | unparsed {stats['unparsed']} errors {stats['errors']}")
    json.dump({"summary": out, "rows": rows}, open(sys.argv[1].replace(".json", f".judged-{MODEL}.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
