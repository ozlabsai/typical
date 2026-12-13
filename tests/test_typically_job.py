"""scripts/typically_job.py orchestration + the /api/typically/train endpoints, with the subprocess layer faked. No network, no pods.
uv run --with pytest --with fastapi --with httpx pytest tests/test_typically_job.py -q"""
import json
import subprocess
import re
import sys
import tarfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "site"), str(ROOT / "scripts")]
import server  # noqa: E402  (also puts inference/ + scripts/ on sys.path)
import typically_job as tj  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

SLUG, TOKEN = "acme", "hf_SECRET_TOKEN"


class FakeCli:
    """Stands in for typically_job._run: records argv, simulates runpodctl / ssh / scp / git."""

    def __init__(self, polls=(), fail_on=None, pods=(), on_get=None):
        self.calls, self.polls, self.fail_on, self.pods, self.on_get = [], list(polls), fail_on, list(pods), on_get
        self.tar_names = []

    def __call__(self, argv, timeout, out=None):
        self.calls.append(argv)
        prog, sub = argv[0], (argv[2] if argv[0] == "runpodctl" else "")
        if self.fail_on and self.fail_on(argv):
            raise RuntimeError("boom")
        if prog == "runpodctl" and sub == "create":
            self.pods.append({"id": "pod1", "name": argv[argv.index("--name") + 1]})
            return json.dumps({"id": "pod1", "machine": {"gpuDisplayName": "H100 SXM"}})
        if prog == "runpodctl" and sub == "list":
            return json.dumps(self.pods)
        if prog == "runpodctl" and sub == "get":
            self.on_get and self.on_get()
            return json.dumps({"ssh": {"ip": "1.2.3.4", "port": 2222}})
        if prog == "runpodctl" and sub == "delete":
            self.pods = [p for p in self.pods if p["id"] != argv[3]]
            return ""
        if prog == "git":
            return "README.md\nsite/server.py\nscripts/typically_job.py\n"
        if prog == "ssh":
            return self.polls.pop(0) if "job.pid" in argv[-1] and "kill" in argv[-1] and self.polls else ""
        if prog == "scp":
            src = argv[-2]
            if src.endswith("repo.tar.gz"):
                self.tar_names = tarfile.open(src).getnames()
            if src.startswith("root@"):   # download: create the file the caller expects
                Path(argv[-1]).write_text("x")
            return ""
        raise AssertionError(argv)

    def deleted(self):
        return [a for a in self.calls if a[:3] == ["runpodctl", "pod", "delete"]]

    def deleted_ids(self):
        return {a[3] for a in self.deleted()}


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".cache/huggingface").mkdir(parents=True)
    (home / ".cache/huggingface/token").write_text(TOKEN)
    monkeypatch.setenv("HOME", str(home))
    (tmp_path / "key.pub").write_text("ssh-ed25519 AAAA test")
    monkeypatch.setattr(tj, "KEY", tmp_path / "key")
    monkeypatch.setattr(tj, "TYPICALLY", tmp_path / "typ")
    monkeypatch.setattr(server, "TYPICALLY", tmp_path / "typ")
    jd = tmp_path / "typ" / "jobs" / SLUG
    (jd / "eval").mkdir(parents=True)
    for f in ("train.jsonl", "val.jsonl", "eval/import_oneliner.jsonl"):
        (jd / f).write_text("{}\n")
    monkeypatch.setattr(tj, "_ACTIVE", {})
    monkeypatch.setattr(tj, "RUNNING", {})
    monkeypatch.setattr(server, "_jobs", tj.RUNNING)   # the same registry, as in server.py
    monkeypatch.setattr(tj, "_STOP", set())
    monkeypatch.setattr(tj.time, "sleep", lambda s: None)
    monkeypatch.setattr(tj, "POLL_S", 0)
    history = []
    real = tj.write_status
    monkeypatch.setattr(tj, "write_status", lambda *a, **k: history.append(a[1]) or real(*a, **k))
    return history


def use(monkeypatch, cli):
    monkeypatch.setattr(tj, "_run", cli)
    return cli


ALIVE = "ALIVE\n"
POLLS = [ALIVE + "step 200 bucket C loss 0.3\n", ALIVE + "step 400 val_nll 0.3\nruns/co_acme best step 350\n",
         "EXIT 0\nJOB_DONE\n"]


def put_status(slug, **kw):
    d = tj.job_dir(slug)
    d.mkdir(parents=True, exist_ok=True)
    (d / "status.json").write_text(json.dumps(kw))


def test_success_phases_download_and_delete(env, monkeypatch, tmp_path):
    cli = use(monkeypatch, FakeCli(POLLS))
    logs = []
    tj.run(SLUG, logs.append)
    phases = [p for i, p in enumerate(env) if i == 0 or p != env[i - 1]]
    assert phases == ["queued", "starting_gpu", "uploading", "training", "evaluating", "downloading", "done"]
    assert len(cli.deleted()) == 1 and cli.pods == []
    st = tj.read_status(SLUG)
    assert st["phase"] == "done" and st["pod_id"] == "pod1"
    created = next(a for a in cli.calls if a[:3] == ["runpodctl", "pod", "create"])
    assert re.fullmatch(rf"typically-job-{SLUG}-[0-9a-f]{{8}}", created[created.index("--name") + 1])
    assert created[created.index("--name") + 1].endswith(st["job_id"])
    res = tmp_path / "typ/results/co_acme"
    assert {p.name for p in res.iterdir()} == {"best.pt", "eval_co.json", "base_eval_co.json", "reveal.json"}
    assert "data_co_acme/train.jsonl" in cli.tar_names and "data_co_acme/eval/import_oneliner.jsonl" in cli.tar_names
    assert "README.md" in cli.tar_names and not any(n.startswith("site/") for n in cli.tar_names)
    assert not any(TOKEN in " ".join(a) for a in cli.calls) and not any(TOKEN in m for m in logs)


def test_pod_reveal_is_pulled_fresh_and_served_without_loading_a_model(env, monkeypatch):
    import torch

    class Cli(FakeCli):   # the pod's real files: a small-base best.pt and the reveal it scored
        def __call__(self, argv, timeout, out=None):
            r = super().__call__(argv, timeout, out)
            if argv[0] == "scp" and argv[-1].endswith("best.pt"):
                torch.save({"args": {"backbone": tj.RELEASED_ARGS["small"]["backbone"]}}, argv[-1])
            elif argv[0] == "scp" and argv[-1].endswith("reveal.json"):
                Path(argv[-1]).write_text(json.dumps({"base": "typical-small", "n_cases": 3}))
            return r
    use(monkeypatch, Cli(POLLS))
    tj.run(SLUG, lambda m: None)
    monkeypatch.setattr(server, "get_model", lambda n: pytest.fail("the pod's reveal must be a cache hit"))
    r = TestClient(server.app).get(f"/api/typically/results/{SLUG}")
    assert r.status_code == 200 and r.json()["n_cases"] == 3


def test_a_missing_pod_reveal_does_not_fail_the_job_or_keep_a_stale_one(env, monkeypatch, tmp_path):
    stale = tmp_path / "typ/results/co_acme/reveal.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    use(monkeypatch, FakeCli(POLLS, fail_on=lambda a: a[0] == "scp" and a[-1].endswith("reveal.json")))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "done" and (stale.parent / "best.pt").exists() and not stale.exists()


def test_names_are_unique_and_prefix_pods_are_never_touched(env, monkeypatch):
    # another live job of a similarly named slug: same "typically-job-acme" prefix, active in this process
    put_status("acme2", phase="training", job_id="cafe1234", pod_id="podX", updated_at=tj._now())
    tj._ACTIVE["cafe1234"] = None
    cli = use(monkeypatch, FakeCli(POLLS, pods=[{"id": "podX", "name": "typically-job-acme2-cafe1234"}]))
    tj.run(SLUG, lambda m: None)
    tj.run(SLUG, lambda m: None)
    names = [a[a.index("--name") + 1] for a in cli.calls if a[:3] == ["runpodctl", "pod", "create"]]
    assert len(set(names)) == 2   # two runs of one slug never share a pod name
    assert cli.deleted_ids() == {"pod1"} and [p["id"] for p in cli.pods] == ["podX"]


def test_unparseable_create_deletes_only_the_exact_name(env, monkeypatch):
    class Cli(FakeCli):
        def __call__(self, argv, timeout, out=None):
            if argv[:3] == ["runpodctl", "pod", "create"]:
                self.calls.append(argv)
                self.pods.append({"id": "pod9", "name": argv[argv.index("--name") + 1]})   # created, but the reply is garbage
                return "not json"
            return super().__call__(argv, timeout, out)
    put_status("acme2", phase="training", job_id="cafe1234", updated_at=tj._now())
    tj._ACTIVE["cafe1234"] = None
    cli = use(monkeypatch, Cli(pods=[{"id": "podX", "name": "typically-job-acme2-cafe1234"}]))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "failed"
    assert cli.deleted_ids() == {"pod9"} and [p["id"] for p in cli.pods] == ["podX"]


def test_reconcile_deletes_stale_and_unknown_but_not_other_pods(env, monkeypatch):
    old = (datetime.now(timezone.utc) - timedelta(minutes=100)).isoformat(timespec="seconds")
    put_status("stale", phase="training", job_id="aaaa1111", pod_id="p_stale", updated_at=old)
    put_status("live", phase="training", job_id="bbbb2222", pod_id="p_live", updated_at=tj._now())
    put_status("other", phase="training", job_id="cccc3333", pod_id="p_other_live", updated_at=tj._now())   # another process, alive: KEEP
    silent = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat(timespec="seconds")
    put_status("orphan", phase="training", job_id="ffff6666", pod_id="p_orphan", updated_at=silent)   # another process, no heartbeat
    put_status("finished", phase="done", job_id="eeee5555", pod_id="p_done", updated_at=tj._now())
    tj._ACTIVE.update(dict.fromkeys(["aaaa1111", "bbbb2222", "eeee5555"]))
    pod = lambda i, n: {"id": i, "name": n}
    cli = use(monkeypatch, FakeCli(pods=[pod("p_stale", "typically-job-stale-aaaa1111"), pod("p_live", "typically-job-live-bbbb2222"),
                                         pod("p_other_live", "typically-job-other-cccc3333"), pod("p_orphan", "typically-job-orphan-ffff6666"),
                                         pod("p_done", "typically-job-finished-eeee5555"),
                                         pod("p_ghost", "typically-job-ghost-dddd4444"), pod("p_other", "someone-elses-pod"),
                                         pod("p_prefix", "typically-spike-1")]))
    logs = []
    assert set(tj.reconcile(logs.append)) == {"p_stale", "p_orphan", "p_done", "p_ghost"}
    assert cli.deleted_ids() == {"p_stale", "p_orphan", "p_done", "p_ghost"} and len(logs) == 5
    assert {p["id"] for p in cli.pods} == {"p_live", "p_other_live", "p_other", "p_prefix"}   # a second server must not kill a live job
    # the orphan's process is gone: its card must not say "training" forever; live jobs (ours or another process's) are untouched
    st = tj.read_status("orphan")
    assert (st["phase"], st["code"], st["job_id"]) == ("failed", "failed_restart", "ffff6666") and "Nothing is left running" in st["message"]
    assert [tj.read_status(s)["phase"] for s in ("stale", "live", "other")] == ["training"] * 3


def test_reconcile_fails_an_orphaned_status_even_without_a_pod(env, monkeypatch):
    silent = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat(timespec="seconds")
    put_status("prep", phase="queued", code="preparing", updated_at=silent)   # the server died while preparing: no pod ever existed
    put_status("mine", phase="queued", code="preparing", updated_at=silent)
    tj.RUNNING["mine"] = None   # still preparing in this process (a long enrichment): not an orphan
    use(monkeypatch, FakeCli())
    tj.reconcile(lambda m: None)
    assert tj.read_status("prep")["code"] == "failed_restart" and tj.read_status("mine")["phase"] == "queued"


def test_shutdown_deletes_the_pods_of_running_jobs_and_fails_their_status(env, monkeypatch):
    started, release = threading.Event(), threading.Event()

    class Cli(FakeCli):   # the job hangs in a long call (an upload, a poll) while the server exits
        def __call__(self, argv, timeout, out=None):
            if argv[0] == "ssh" and "job.pid" in argv[-1] and "kill" in argv[-1]:
                started.set()
                release.wait(5)
            return super().__call__(argv, timeout, out)
    cli = use(monkeypatch, Cli([ALIVE] * 10))
    tj.RUNNING.update({SLUG: None, "prepping": None})
    tj.write_status("prepping", "queued", "Preparing", "preparing")
    job = threading.Thread(target=tj.run, args=(SLUG, lambda m: None))
    job.start()
    assert started.wait(5)
    tj.shutdown(timeout=5, log=lambda m: None)
    st = tj.read_status(SLUG)
    assert cli.deleted_ids() == {"pod1"} and cli.pods == []
    assert (st["phase"], st["code"]) == ("failed", "failed_restart") and "Nothing is left running" in st["message"]
    assert tj.read_status("prepping")["code"] == "failed_restart"
    release.set()   # had the process lived on, the job thread stops at its next call and keeps the outcome shutdown wrote
    job.join(5)
    assert tj.read_status(SLUG)["code"] == "failed_restart" and len(cli.deleted()) == 1


def test_run_reconciles_before_creating_a_pod(env, monkeypatch):
    cli = use(monkeypatch, FakeCli(POLLS, pods=[{"id": "leak", "name": "typically-job-old-00000000"}]))
    tj.run(SLUG, lambda m: None)
    kinds = [a[2] for a in cli.calls if a[0] == "runpodctl"]
    assert kinds.index("delete") < kinds.index("create") and "leak" in cli.deleted_ids()


def test_snapshot_is_taken_before_the_pod_exists(env, monkeypatch):
    cli = use(monkeypatch, FakeCli(POLLS))
    tj.run(SLUG, lambda m: None)
    order = [a[0] if a[0] != "runpodctl" else a[2] for a in cli.calls]
    assert order.index("git") < order.index("create")


def test_bad_slug_rejected(env):
    for bad in ("../x", "Acme", "", "a" * 41, "a-b"):
        with pytest.raises(ValueError):
            tj.run(bad, lambda m: None)


def test_deadline_raises():
    j = tj.Job(SLUG, lambda m: None, Path("."))
    j.deadline = time.monotonic() - 1
    with pytest.raises(tj.Deadline):
        j.call(["true"], 10)


def test_calls_are_capped_by_the_remaining_budget(env, monkeypatch):
    seen = []
    monkeypatch.setattr(tj, "_run", lambda argv, timeout, out=None: seen.append(timeout) or "")
    j = tj.Job(SLUG, lambda m: None, Path("."))
    j.call(["true"], 10_000)
    j.deadline = time.monotonic() + 5
    j.call(["true"], 10_000)
    assert seen[0] <= tj.DEADLINE_S and seen[1] <= 5
    j = tj.Job(SLUG, lambda m: None, Path("."), "medium")   # the medium base gets twice the budget
    assert j.deadline - time.monotonic() > tj.DEADLINE_S * 1.9


def test_deadline_mid_run_fails_and_still_deletes_pod(env, monkeypatch):
    monkeypatch.setattr(tj, "DEADLINE_S", 0.5)
    cli = use(monkeypatch, FakeCli(POLLS, on_get=lambda: threading.Event().wait(0.6)))   # the budget runs out while the pod boots
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "failed" and "minutes" in tj.read_status(SLUG)["message"]
    assert tj.read_status(SLUG)["code"] == "failed_timeout"
    assert cli.deleted_ids() == {"pod1"} and cli.pods == []


def test_poll_timeout_deletes_pod(env, monkeypatch):
    monkeypatch.setattr(tj, "DEADLINE_S", 0.3)
    monkeypatch.setattr(tj.time, "sleep", lambda s: time.monotonic() and threading.Event().wait(0.01))
    cli = use(monkeypatch, FakeCli([ALIVE + "step 10 x\n"] * 10_000))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "failed" and "minutes" in tj.read_status(SLUG)["message"]
    assert len(cli.deleted()) == 1 and cli.pods == []


def test_exception_mid_upload_deletes_pod(env, monkeypatch):
    cli = use(monkeypatch, FakeCli(POLLS, fail_on=lambda a: a[0] == "scp" and a[-2].endswith("repo.tar.gz")))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "failed" and env[-1] == "failed" and tj.read_status(SLUG)["code"] == "failed_infra"
    assert "boom" not in tj.read_status(SLUG)["message"]   # raw error text (IPs, paths) stays in job.log
    assert not any(a[0] == "ssh" and "job.sh" in a[-1] for a in cli.calls)   # never launched
    assert len(cli.deleted()) == 1 and cli.pods == []


def test_dead_chain_without_exit_code_is_a_failure(env, monkeypatch):
    cli = use(monkeypatch, FakeCli([ALIVE + "step 50 x\n", "DEAD\nstep 50 x\nJOB_DONE\n"]))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "failed" and len(cli.deleted()) == 1


def test_nonzero_exit_fails_even_if_the_log_says_done(env, monkeypatch):
    cli = use(monkeypatch, FakeCli([ALIVE + "step 50 x\n", "EXIT 1\nTraceback (most recent call last)\nJOB_DONE\n"]))
    tj.run(SLUG, lambda m: None)
    st = tj.read_status(SLUG)
    assert st["phase"] == "failed" and st["code"] == "failed_training" and "stopped with an error" in st["message"] and "exit" not in st["message"] and len(cli.deleted()) == 1


def test_traceback_in_log_alone_does_not_fail_a_zero_exit(env, monkeypatch):
    use(monkeypatch, FakeCli([ALIVE + "Traceback (a warning)\n", "EXIT 0\nTraceback (a warning)\n"]))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "done" and tj.read_status(SLUG)["code"] == "done"


def teach(c, name, **kw):
    """/teach with the dataset build stubbed (tests/test_typically.py covers the real one): the job gating is under test."""
    return c.post("/api/typically/teach", json={"records_token": "a" * 32, "plan": {}, "name": name, **kw})


@pytest.fixture
def stub_build(monkeypatch):
    monkeypatch.setattr(server, "_plan_records", lambda req, slug: [])
    monkeypatch.setattr(server, "_build_plan", lambda req, slug, records, progress=None: {
        "rows": {"train": 1}, "synthetic": 0, "translated": {"train": 0, "eval": {}}, "llm_calls": 0, "llm_failed": 0, "warnings": []})


def idle():
    for _ in range(250):   # the slug is released when the job thread ends (env patches time.sleep away)
        if not server._jobs:
            return
        threading.Event().wait(0.02)


def test_teach_endpoint_409_while_active(env, monkeypatch, stub_build):
    c = TestClient(server.app)
    gate = threading.Event()
    monkeypatch.setattr(tj, "run", lambda slug, log, base, steps, **k: gate.wait(5))
    r = teach(c, "Acme")
    assert r.status_code == 200 and r.json()["phase"] == "queued"
    assert teach(c, "Acme").status_code == 409   # its job is active
    assert teach(c, "other").status_code == 200
    gate.set()
    idle()
    assert teach(c, "Acme").status_code == 200
    idle()
    assert c.get("/api/typically/train/none").status_code == 404
    for gone in ("train", "build", "preview", "models"):   # v1 endpoints: no client calls them; every new model goes through /teach
        assert c.post(f"/api/typically/{gone}", json={}).status_code in (404, 405), gone


def test_cors_is_local_only():
    c = TestClient(server.app)
    hdr = lambda o: c.get("/api/health", headers={"Origin": o}).headers.get("access-control-allow-origin")
    assert hdr("http://127.0.0.1:8787") == "http://127.0.0.1:8787" and hdr("https://evil.example") is None


def test_deadline_message_names_the_bases_budget():
    for base, minutes in (("small", 75), ("medium", 150)):
        j = tj.Job(SLUG, lambda m: None, Path("."), base)
        j.deadline = time.monotonic() - 1
        with pytest.raises(tj.Deadline, match=f"{minutes} minutes"):
            j.call(["true"], 10)


def test_base_and_steps_reach_the_pod_script_and_status(env, monkeypatch):
    sh = []
    class Cli(FakeCli):
        def __call__(self, argv, timeout, out=None):
            if argv[0] == "scp" and argv[-1].endswith("/workspace/job.sh"):
                sh.append(Path(argv[-2]).read_text())
            return super().__call__(argv, timeout, out)
    use(monkeypatch, Cli(["ALIVE\nstep 200 x\n", "EXIT 0\n"]))
    tj.run(SLUG, lambda m: None, "medium", 800)
    assert f"typically_spike_pod.sh job {SLUG} medium 800" in sh[0]
    st = tj.read_status(SLUG)
    assert st["phase"] == "done" and st["base"] == "medium" and st["steps"] == 800


def test_progress_is_measured_against_the_requested_steps(env, monkeypatch):
    seen, real = [], tj.write_status
    monkeypatch.setattr(tj, "write_status", lambda *a, **k: seen.append(k.get("progress")) or real(*a, **k))
    use(monkeypatch, FakeCli([ALIVE + "step 100 x\n", "EXIT 0\n"]))
    tj.run(SLUG, lambda m: None, "small", 200)
    assert 0.5 in seen   # 100 of 200 steps


def test_bad_base_or_steps_rejected(env):
    for base, steps in (("large", 400), ("small", 123)):
        with pytest.raises(ValueError):
            tj.run(SLUG, lambda m: None, base, steps)


def test_reconcile_uses_the_bases_stale_limit(env, monkeypatch):
    age = lambda m: (datetime.now(timezone.utc) - timedelta(minutes=m)).isoformat(timespec="seconds")
    put_status("s", phase="training", job_id="aaaa1111", updated_at=age(100), base="small")
    put_status("m", phase="training", job_id="bbbb2222", updated_at=age(100), base="medium")   # 100 min < 180 min
    tj._ACTIVE.update(dict.fromkeys(["aaaa1111", "bbbb2222"]))
    pod = lambda i, n: {"id": i, "name": n}
    cli = use(monkeypatch, FakeCli(pods=[pod("ps", "typically-job-s-aaaa1111"), pod("pm", "typically-job-m-bbbb2222")]))
    assert tj.reconcile(lambda m: None) == ["ps"] and cli.deleted_ids() == {"ps"}


def test_train_flags_come_from_the_base_checkpoint_args():
    def flags(base, args):
        f = tj.train_flags("acme", 200, "co_acme", args, base)
        return {f[i]: f[i + 1] for i in range(len(f) - 1) if f[i].startswith("--")}, f
    small, _ = flags("small", tj.RELEASED_ARGS["small"])
    medium, m_all = flags("medium", tj.RELEASED_ARGS["medium"])
    assert (small["--backbone"], small["--tap_layer"], small["--nc_render"], small["--grad_accum"]) == ("Qwen/Qwen3-1.7B-Base", "20", "semif", "8")
    assert (medium["--backbone"], medium["--tap_layer"], medium["--nc_render"], medium["--grad_accum"]) == ("Qwen/Qwen3.5-4B-Base", "23", "letters_nonull", "16")
    assert "--grad_ckpt" in m_all and medium["--steps"] == medium["--eval_every"] == "200" and medium["--best_on"] == "data_co_acme_val"
    assert not any(" " in x for x in m_all)   # the pod script word-splits this list
    # a checkpoint the table has never seen still drives the flags (runtime args win over the table)
    other, _ = flags("small", {**tj.RELEASED_ARGS["small"], "tap_layer": 99})
    assert other["--tap_layer"] == "99"


def test_teach_takes_base_and_steps(env, monkeypatch, stub_build):
    seen = []
    monkeypatch.setattr(tj, "run", lambda slug, log, base, steps, **k: seen.append((base, steps)))
    c = TestClient(server.app)
    assert teach(c, "Acme", base="medium", settings={"steps": 800}).status_code == 200
    idle()
    assert seen == [("medium", 800)]
    assert teach(c, "Acme", settings={"steps": 123}).status_code == 422
    assert teach(c, "Acme", base="huge").status_code == 422


def test_status_code_field(env):
    assert tj.write_status(SLUG, "starting_gpu", "x")["code"] == "gpu_starting"
    assert tj.write_status(SLUG, "training", "x", "baseline")["code"] == "baseline"
    assert tj.write_status(SLUG, "done", "x")["code"] == "done"
    assert tj.read_status(SLUG)["code"] == "done"


# -- a flaky / down RunPod API
@pytest.fixture
def clock(monkeypatch):
    """Fake monotonic time: sleep advances it; a failing API call advances it by its timeout."""
    t = [1000.0]
    monkeypatch.setattr(tj.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(tj.time, "sleep", lambda s: t.__setitem__(0, t[0] + s))
    return t


def failing(clock, sub, times=10**9, cost=60):
    """fail_on for FakeCli: `runpodctl pod <sub>` times out (costing `cost` s) the first `times` calls."""
    n = [0]
    def fail(argv):
        if argv[0] == "runpodctl" and argv[2] == sub and n[0] < times:
            n[0] += 1
            clock[0] += cost
            return True
    return fail


def gets(cli):
    return [a for a in cli.calls if a[:3] == ["runpodctl", "pod", "get"]]


def test_provider_down_while_booting_is_failed_provider_and_deletes(env, monkeypatch, clock):
    cli = use(monkeypatch, FakeCli(POLLS, fail_on=failing(clock, "get")))
    tj.run(SLUG, lambda m: None)
    st = tj.read_status(SLUG)
    assert (st["phase"], st["code"], st["message"]) == ("failed", "failed_provider", tj.PROVIDER_DOWN + " Nothing is left running.")
    assert len(gets(cli)) == len(tj.RETRY_S) + 1 and cli.deleted_ids() == {"pod1"} and cli.pods == []


def test_api_failures_while_booting_are_not_boot_time(env, monkeypatch, clock):
    # two failed gets cost 2 x 200 s + backoff: past READY_S of wall clock, but not of boot time
    class Cli(FakeCli):   # the first answered get has no ssh yet, so the wait loop goes round again
        def __call__(self, argv, timeout, out=None):
            if argv[:3] == ["runpodctl", "pod", "get"] and len(gets(self)) == 2:
                self.calls.append(argv)
                return json.dumps({})
            return super().__call__(argv, timeout, out)
    cli = use(monkeypatch, Cli(POLLS, fail_on=failing(clock, "get", times=2, cost=200)))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "done" and len(gets(cli)) == 4 and cli.pods == []


def test_a_flaky_api_is_capped_by_the_total_readiness_wait(env, monkeypatch, clock):
    class Cli(FakeCli):   # every get succeeds after 3 failures, but the pod never shows ssh
        def __call__(self, argv, timeout, out=None):
            if argv[:3] == ["runpodctl", "pod", "get"]:
                self.calls.append(argv)
                if len(gets(self)) % 4:
                    clock[0] += 60
                    raise RuntimeError("timed out")
                return json.dumps({})
            return super().__call__(argv, timeout, out)
    cli = use(monkeypatch, Cli(POLLS))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["code"] == "failed_provider" and cli.pods == []
    assert len(gets(cli)) < 40   # gave up on the WAIT_CAP_S, long before READY_S of boot time had passed


def test_create_that_errored_but_went_through_is_adopted_not_repeated(env, monkeypatch, clock):
    class Cli(FakeCli):
        def __call__(self, argv, timeout, out=None):
            r = super().__call__(argv, timeout, out)
            if argv[:3] == ["runpodctl", "pod", "create"] and len(self.calls) and sum(a[:3] == argv[:3] for a in self.calls) == 1:
                raise RuntimeError("runpodctl pod timed out after 180s")   # RunPod made the pod, the reply was lost
            return r
    cli = use(monkeypatch, Cli(POLLS))
    tj.run(SLUG, lambda m: None)
    assert sum(a[:3] == ["runpodctl", "pod", "create"] for a in cli.calls) == 1
    assert tj.read_status(SLUG)["phase"] == "done" and cli.deleted_ids() == {"pod1"} and cli.pods == []


def test_no_gpu_is_not_retried_and_not_a_provider_failure(env, monkeypatch, clock):
    class Cli(FakeCli):
        def __call__(self, argv, timeout, out=None):
            if argv[:3] == ["runpodctl", "pod", "create"]:
                self.calls.append(argv)
                raise RuntimeError('runpodctl pod failed (1): {"error":"There are no instances currently available"}')
            return super().__call__(argv, timeout, out)
    cli = use(monkeypatch, Cli())
    tj.run(SLUG, lambda m: None)
    st = tj.read_status(SLUG)
    assert st["code"] == "failed_no_gpu" and "No GPU" in st["message"] and "instances" not in st["message"]
    assert sum(a[:3] == ["runpodctl", "pod", "create"] for a in cli.calls) == 1


def test_a_503_is_a_flaky_api_not_no_capacity(env, monkeypatch, clock):
    class Cli(FakeCli):
        def __call__(self, argv, timeout, out=None):
            if argv[:3] == ["runpodctl", "pod", "create"]:
                self.calls.append(argv)
                raise RuntimeError('runpodctl pod failed (1): {"error":"503 Service Unavailable"}')
            return super().__call__(argv, timeout, out)
    cli = use(monkeypatch, Cli())
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["code"] == "failed_provider"
    assert sum(a[:3] == ["runpodctl", "pod", "create"] for a in cli.calls) == len(tj.RETRY_S) + 1


def test_provider_down_at_create_is_failed_provider(env, monkeypatch, clock):
    cli = use(monkeypatch, FakeCli(fail_on=failing(clock, "create")))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["code"] == "failed_provider"
    assert sum(a[:3] == ["runpodctl", "pod", "create"] for a in cli.calls) == len(tj.RETRY_S) + 1


def test_delete_retries_until_confirmed(env, monkeypatch, clock):
    flaky = failing(clock, "delete", times=2)
    cli = use(monkeypatch, FakeCli(POLLS, fail_on=flaky))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "done" and len(cli.deleted()) == 3 and cli.pods == []


def test_unconfirmed_delete_does_not_claim_nothing_is_billing(env, monkeypatch, clock):
    fail_get, fail_delete = failing(clock, "get"), failing(clock, "delete")
    cli = use(monkeypatch, FakeCli(POLLS, fail_on=lambda a: fail_get(a) or fail_delete(a)))
    logs = []
    tj.run(SLUG, logs.append)
    st = tj.read_status(SLUG)
    assert st["phase"] == "failed" and st["code"] == "failed" and "billing" not in st["message"] and "couldn't confirm" in st["message"]
    assert cli.pods and any("WARNING" in m for m in logs)


def test_runpodctl_error_json_is_kept_from_under_the_usage_text(monkeypatch):
    out = 'Usage:\n  runpodctl pod get <pod-id>\n' + 'x\n' * 300 + '{"error":"request failed: context deadline exceeded"}\n'
    monkeypatch.setattr(tj.subprocess, "run", lambda *a, **k: tj.subprocess.CompletedProcess(a, 1, "", out))
    with pytest.raises(RuntimeError, match="context deadline exceeded"):
        tj._run(["runpodctl", "pod", "get", "x"], 5)


def test_hosted_prefix_never_touches_local_pods(env, monkeypatch):
    monkeypatch.setattr(tj, "POD_PREFIX", "typically-hosted-job-")   # deploy/serve.sh: a hosted server and a local one share the account
    cli = use(monkeypatch, FakeCli(pods=[{"id": "local", "name": "typically-job-ghost-dddd4444"},
                                         {"id": "hosted", "name": "typically-hosted-job-ghost-eeee5555"}]))
    assert tj.reconcile(lambda m: None) == ["hosted"] and cli.deleted_ids() == {"hosted"}


# -- the live card: milestones (status.json events), the GPU panel, denser curves
def test_pod_milestones_become_events_and_gpu_stats(env, monkeypatch):
    mark = lambda k, d="": f"[typically] {k} 2026-10-06T08:0{len(k) % 10}:00Z {d}\n"
    polls = [ALIVE + mark("gpu_assigned", "NVIDIA H100 80GB HBM3 · 80 GB") + "[gpu] 0, 1, 81559\n" + mark("model_download"),
             ALIVE + mark("model_download", "3.4 GB") + mark("model_load", "28") + "[gpu] \n" + mark("train")
             + "step 10 bucket C loss 0.5 step_time 0.6s tok/s 12000 lr_tower 1e-4 lr_lora 1e-5\n[gpu] 87, 30000, 81559\n",
             ALIVE + mark("testing", "28"), "EXIT 0\n"]
    use(monkeypatch, FakeCli(polls))
    tj.run(SLUG, lambda m: None)
    phases = [p for i, p in enumerate(env) if i == 0 or p != env[i - 1]]
    assert phases == ["queued", "starting_gpu", "uploading", "training", "evaluating", "downloading", "done"]   # "testing" alone moves to evaluating
    st = tj.read_status(SLUG)
    ev = {e["key"]: e for e in st["events"]}
    assert list(ev) == ["gpu_request", "gpu_assigned", "upload", "env", "model_download", "model_load", "train", "testing", "fetch", "done", "gpu_off"]
    assert ev["gpu_assigned"]["detail"] == "NVIDIA H100 80GB HBM3 · 80 GB" and "2026-10-06T08:0" not in ev["gpu_assigned"]["t"]   # pod's name, local time kept
    assert ev["model_download"] == {"t": "2026-10-06T08:04:00Z", "key": "model_download", "detail": "3.4 GB"}   # upserted, first time kept
    assert ev["upload"]["n"] == 1 and ev["upload"]["detail"].endswith("MB") and ev["testing"]["detail"] == "28"
    assert st["gpu"] == {"util": 87, "mem_used": 30000, "mem_total": 81559, "tok_s": 12000}   # the last well-formed sample


def test_a_failure_is_an_event_after_the_last_milestone_and_the_gpu_off_follows(env, monkeypatch):
    use(monkeypatch, FakeCli([ALIVE + "[typically] model_download 2026-10-06T08:00:00Z\n", "EXIT 1\n"]))
    tj.run(SLUG, lambda m: None)
    st = tj.read_status(SLUG)
    assert st["phase"] == "failed" and st["code"] == "failed_training"
    assert [e["key"] for e in st["events"]][-3:] == ["model_download", "failed", "gpu_off"]


def test_queued_resets_events_unless_prepared(env, monkeypatch):
    tj.write_status(SLUG, "queued", "Preparing", "preparing", events=[tj.event("prepare")])
    tj.add_events(SLUG, tj.event("synthetic", n=3, of=10), tj.event("synthetic", n=10, of=10))
    st = tj.read_status(SLUG)
    assert [(e["key"], e.get("n")) for e in st["events"]] == [("prepare", None), ("synthetic", 10)]
    use(monkeypatch, FakeCli(["EXIT 0\n"]))
    tj.run(SLUG, lambda m: None, prepared=True)
    assert [e["key"] for e in tj.read_status(SLUG)["events"]][:3] == ["prepare", "synthetic", "gpu_request"]
    tj.run(SLUG, lambda m: None)   # a plain retrain starts a clean card
    assert tj.read_status(SLUG)["events"][0]["key"] == "gpu_request"


def test_dense_loss_and_val_agreement_series(tmp_path):
    lines = [f"step {s} bucket C loss {1 / s:.4f} step_time 0.5s tok/s 9000 lr_tower 1e-4 lr_lora 1e-5" for s in range(10, 101, 10)]
    lines += ["step 50 val_nll 0.4", "step 50 best_on_nll 0.3 (x=0.3)", "step 50 best_on_acc 0.6400", "[gpu] 50, 1, 2", "[typically] train 2026-10-06T08:00:00Z"]
    f = tmp_path / "pod.log"
    f.write_text("ALIVE\n" + "\n".join(lines) + "\n")
    s = tj.log_series(f)
    assert s["step"] == list(range(10, 101, 10)) and None not in s["loss"]
    assert s["acc"][s["step"].index(50)] == 0.64 and s["val"].count(None) == 9
    flags = tj.train_flags("acme", 400, "co_acme", tj.RELEASED_ARGS["small"])
    assert flags[flags.index("--log_every") + 1] == "10" and flags[flags.index("--val_every") + 1] == "50"


def test_stop_mid_training_deletes_the_pod_and_says_stopped(env, monkeypatch):
    class Cli(FakeCli):   # the user presses Stop while the first training poll is answered
        def __call__(self, argv, timeout, out=None):
            if argv[0] == "ssh" and "job.pid" in argv[-1] and "kill" in argv[-1]:
                tj.stop(SLUG)
            return super().__call__(argv, timeout, out)
    cli = use(monkeypatch, Cli(POLLS))
    tj.run(SLUG, lambda m: None)
    st = tj.read_status(SLUG)
    assert (st["phase"], st["code"], st["message"]) == ("failed", "stopped", "You stopped this training run. Nothing is left running.")
    assert cli.deleted_ids() == {"pod1"} and cli.pods == []
    tj._STOP.discard(SLUG)


def test_failed_is_written_only_after_the_pod_is_deleted(env, monkeypatch):
    cli = use(monkeypatch, FakeCli([ALIVE + "step 50 x\n", "EXIT 1\n"]))
    seen, real = [], tj.write_status
    monkeypatch.setattr(tj, "write_status", lambda *a, **k: seen.append((a[1], bool(cli.deleted()))) or real(*a, **k))
    tj.run(SLUG, lambda m: None)
    assert seen[-1] == ("failed", True) and all(d for p, d in seen if p == "failed")


def test_delete_also_deletes_the_recorded_pod_the_list_does_not_show(env, monkeypatch):
    class Cli(FakeCli):   # a lagging pod list: the pod exists but is never listed
        def __call__(self, argv, timeout, out=None):
            if argv[:3] == ["runpodctl", "pod", "list"]:
                self.calls.append(argv)
                return "[]"
            return super().__call__(argv, timeout, out)
    cli = use(monkeypatch, Cli())
    j = tj.Job(SLUG, lambda m: None, Path("."))
    j.pod_id = "pod7"
    assert j.delete() and cli.deleted_ids() == {"pod7"}
    assert j.delete() and len(cli.deleted()) == 1   # once gone, a second delete (shutdown + the job's finally) does nothing


def test_done_with_an_unconfirmed_delete_says_so(env, monkeypatch, clock):
    use(monkeypatch, FakeCli(POLLS, fail_on=failing(clock, "delete")))
    tj.run(SLUG, lambda m: None)
    st = tj.read_status(SLUG)
    assert st["phase"] == "done" and st["events"][-1]["key"] == "gpu_off_unconfirmed"


def test_a_failed_download_never_replaces_the_model_already_there(env, monkeypatch, tmp_path):
    res = tmp_path / "typ/results/co_acme"
    res.mkdir(parents=True)
    for f in ("best.pt", "eval_co.json", "reveal.json"):
        (res / f).write_text("old")
    use(monkeypatch, FakeCli(POLLS, fail_on=lambda a: a[0] == "scp" and a[-1].endswith("best.pt")))   # e.g. Stop or a timeout mid-copy
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "failed"
    assert {p.name: p.read_text() for p in res.iterdir()} == {"best.pt": "old", "eval_co.json": "old", "reveal.json": "old"}   # no .incoming


def test_status_writes_are_atomic(env):
    for i in range(3):
        tj.write_status(SLUG, "training", f"x{i}")
        tj.add_events(SLUG, tj.event("env"))
    assert [p.name for p in tj.job_dir(SLUG).iterdir() if "status" in p.name] == ["status.json"]   # tmp + os.replace, nothing left behind


def test_a_stale_stop_never_aborts_the_next_run(env, monkeypatch):
    seen = []
    monkeypatch.setattr(tj, "run", lambda slug, log, base, steps: seen.append(slug in tj._STOP))
    tj.stop(SLUG)   # pressed as the previous run ended
    server.start_job(SLUG)
    idle()
    assert seen == [False]


def test_train_flags_log_to_wandb_only_when_the_pod_has_a_key(monkeypatch):
    base = {k: 1 for k in tj.RELEASED_ARGS["small"]}
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    assert "--wandb" not in tj.train_flags("acme", 200, "co_acme", base)
    monkeypatch.setenv("WANDB_API_KEY", "k")
    assert "--wandb" in tj.train_flags("acme", 200, "co_acme", base)


def test_pod_env_carries_wandb_key_from_netrc_and_a_unique_run_id(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert tj.pod_env("acme", "ab12") == "HF_TOKEN=hf_x\n"
    (tmp_path / ".netrc").write_text("machine api.wandb.ai\n  login user\n  password wb_secret\n")
    (tmp_path / ".netrc").chmod(0o600)
    env = tj.pod_env("acme", "ab12")
    assert "WANDB_API_KEY=wb_secret\n" in env and "WANDB_RUN_ID=acme-ab12\n" in env and "WANDB_PROJECT=decision-factory\n" in env


def test_empty_wandb_key_opts_out_even_with_netrc(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".netrc").write_text("machine api.wandb.ai\n  login user\n  password wb_secret\n")
    (tmp_path / ".netrc").chmod(0o600)
    monkeypatch.setenv("WANDB_API_KEY", "")
    assert tj.pod_env("acme", "ab12") == "HF_TOKEN=hf_x\n"


def test_research_step_counts_run_from_the_cli_with_a_deadline_that_scales(tmp_path):
    short = tj.Job("acme", lambda m: None, tmp_path, "medium", 800)
    long = tj.Job("acme", lambda m: None, tmp_path, "medium", 3200)
    assert (long.deadline - short.deadline) == pytest.approx(3 * tj.DEADLINE_S * tj.BASES["medium"]["scale"], abs=5)
    with pytest.raises(ValueError):
        tj.Job("acme", lambda m: None, tmp_path, "medium", 1000)


def test_the_app_still_offers_only_the_product_step_counts():
    import typing
    assert set(typing.get_args(server.Settings.model_fields["steps"].annotation)) == {200, 400, 800}


def ssh_down(clock, times=10**9, cost=90):
    """fail_on for FakeCli: the status poll over ssh times out (costing `cost` s) the first `times` calls."""
    n = [0]
    def fail(argv):
        if argv[0] == "ssh" and "job.pid" in argv[-1] and "kill" in argv[-1] and n[0] < times:
            n[0] += 1
            clock[0] += cost
            return True
    return fail


def test_a_network_drop_shorter_than_the_grace_window_does_not_fail_the_run(env, monkeypatch, clock):
    cli = use(monkeypatch, FakeCli(POLLS, fail_on=ssh_down(clock, times=8)))   # ~15 min of failed polls
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "done" and cli.pods == []


def test_a_network_drop_longer_than_the_grace_window_fails_and_deletes(env, monkeypatch, clock):
    cli = use(monkeypatch, FakeCli(POLLS, fail_on=ssh_down(clock)))
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "failed" and cli.deleted_ids() == {"pod1"} and cli.pods == []


def test_delete_keeps_retrying_through_a_long_outage(env, monkeypatch, clock):
    cli = use(monkeypatch, FakeCli(POLLS, fail_on=failing(clock, "delete", times=10)))   # ~15 min of DNS failures
    tj.run(SLUG, lambda m: None)
    st = tj.read_status(SLUG)
    assert st["phase"] == "done" and st["events"][-1]["key"] != "gpu_off_unconfirmed" and cli.pods == []


def offline(clock, minutes):
    """fail_on for FakeCli: this machine has no network for `minutes` (each ssh poll fails as ssh does then)."""
    end = clock[0] + minutes * 60
    def fail(argv):
        if argv[0] == "ssh" and "job.pid" in argv[-1] and "kill" in argv[-1] and clock[0] < end:
            clock[0] += 5
            raise RuntimeError("ssh -n failed (255): ssh: connect to host 1.2.3.4 port 2222: Network is unreachable")
    return fail


def test_this_machine_offline_longer_than_the_grace_window_waits_for_the_pod(env, monkeypatch, clock):
    cli = use(monkeypatch, FakeCli(POLLS, fail_on=offline(clock, 60)))   # the pod trains on; only the deadline ends the wait
    tj.run(SLUG, lambda m: None)
    assert tj.read_status(SLUG)["phase"] == "done" and cli.pods == []


def test_the_pod_deletes_itself_if_the_job_never_comes_back(tmp_path):
    sh = tj.JOB_SH.format(REMOTE="/r", slug="s", base="small", steps=400, limit=4500)
    assert "-lt 4500" in sh and "job.exit" in sh and "RUNPOD_POD_ID" in sh
    (tmp_path / "job.sh").write_text(sh)
    assert subprocess.run(["bash", "-n", str(tmp_path / "job.sh")]).returncode == 0
