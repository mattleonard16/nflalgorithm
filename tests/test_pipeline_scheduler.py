"""Scheduler coverage for the canonical NFL pregame workflow."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from config import config
from pipeline_jobs.service import JobService
from schema_migrations import MigrationManager
from scripts import pipeline_scheduler
from utils.current_week import SeasonOverError

T0 = datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc)


class FakeJob:
    run_id = "run-1"
    job_id = "job-1"
    status = "queued"


@pytest.fixture
def harness(monkeypatch):
    """Stub the clock, schedule, and DB boundary; expose the recorded enqueue calls."""
    state = {"now": T0, "active": False, "week": (2026, 1), "calls": []}

    def resolve():
        if isinstance(state["week"], Exception):
            raise state["week"]
        return state["week"]

    class FakeService:
        def create_pipeline_job(self, **kwargs):
            state["calls"].append(kwargs)
            return FakeJob()

    monkeypatch.setattr(pipeline_scheduler, "_utcnow", lambda: state["now"])
    monkeypatch.setattr(pipeline_scheduler, "resolve_current_week", resolve)
    monkeypatch.setattr(
        pipeline_scheduler,
        "fetchone",
        lambda *a, **k: ("job-0", "run-0", "running") if state["active"] else None,
    )
    monkeypatch.setattr(pipeline_scheduler, "JobService", FakeService)
    monkeypatch.setattr(pipeline_scheduler.config.pipeline, "update_interval_minutes", 360)
    scheduler = pipeline_scheduler.PipelineScheduler.__new__(pipeline_scheduler.PipelineScheduler)
    return scheduler, state


def test_scheduler_routes_current_week_through_production_runner(harness) -> None:
    scheduler, state = harness
    result = scheduler.run_pregame_pipeline()

    call = state["calls"][0]
    assert (call["season"], call["week"], call["source"]) == (2026, 1, "scheduler")
    assert result == {"success": True, "status": "queued", "run_id": "run-1", "job_id": "job-1"}


def test_ticks_in_one_window_share_an_idempotency_key(harness) -> None:
    scheduler, state = harness
    scheduler.run_pregame_pipeline()
    state["now"] = T0 + timedelta(minutes=15)
    scheduler.run_pregame_pipeline()

    keys = [c["idempotency_key"] for c in state["calls"]]
    assert keys[0] == keys[1]


def test_tick_in_the_next_window_gets_a_new_idempotency_key(harness) -> None:
    scheduler, state = harness
    scheduler.run_pregame_pipeline()
    state["now"] = T0 + timedelta(minutes=360)
    scheduler.run_pregame_pipeline()

    keys = [c["idempotency_key"] for c in state["calls"]]
    assert keys[0] != keys[1]


def test_active_job_for_the_week_blocks_enqueue(harness) -> None:
    scheduler, state = harness
    state["active"] = True
    result = scheduler.run_pregame_pipeline()

    assert state["calls"] == []
    assert result["status"] == "skipped"
    assert result["reason"] == "active_job"
    assert (result["run_id"], result["job_id"], result["active_status"]) == (
        "run-0",
        "job-0",
        "running",
    )


def test_offseason_blocks_enqueue(harness) -> None:
    scheduler, state = harness
    state["week"] = SeasonOverError("every scheduled game has already kicked off")
    result = scheduler.run_pregame_pipeline()

    assert state["calls"] == []
    assert result["status"] == "skipped"
    assert result["reason"] == "offseason"


def test_missing_schedule_fails_instead_of_passing_as_offseason(harness) -> None:
    scheduler, state = harness
    state["week"] = ValueError("the schedule frame is empty")

    with pytest.raises(ValueError, match="schedule frame is empty"):
        scheduler.run_pregame_pipeline()
    assert state["calls"] == []


def test_scheduler_surfaces_enqueue_failure(harness, monkeypatch) -> None:
    scheduler, _ = harness

    class BrokenService:
        def create_pipeline_job(self, **kwargs):
            raise RuntimeError("database unavailable")

    monkeypatch.setattr(pipeline_scheduler, "JobService", BrokenService)

    with pytest.raises(RuntimeError, match="database unavailable"):
        scheduler.run_pregame_pipeline()


@pytest.fixture()
def job_database(tmp_path, monkeypatch) -> str:
    db_path = str(tmp_path / "scheduler.db")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setenv("SQLITE_DB_PATH", db_path)
    monkeypatch.setattr(config.database, "backend", "sqlite")
    monkeypatch.setattr(config.database, "path", db_path)
    MigrationManager(db_path).run()
    return db_path


def _scheduler_for(monkeypatch, season: int, week: int, clock: list[datetime] | None = None):
    """A real scheduler on the migrated DB; only the week and the clock are stubbed."""
    clock = clock if clock is not None else [T0]
    scheduler = pipeline_scheduler.PipelineScheduler.__new__(pipeline_scheduler.PipelineScheduler)
    monkeypatch.setattr(pipeline_scheduler, "resolve_current_week", lambda: (season, week))
    monkeypatch.setattr(pipeline_scheduler, "_utcnow", lambda: clock[0])
    monkeypatch.setattr(pipeline_scheduler.config.pipeline, "update_interval_minutes", 360)
    return scheduler


def _job_count() -> int:
    from utils.db import fetchone

    row = fetchone("SELECT COUNT(*) FROM pipeline_jobs")
    return int(row[0]) if row else 0


def test_scheduler_skips_while_a_job_for_the_week_is_queued(monkeypatch, job_database) -> None:
    clock = [T0]
    scheduler = _scheduler_for(monkeypatch, 2026, 3, clock)

    first = scheduler.run_pregame_pipeline()
    # A tick in the next window carries a different idempotency key, so only
    # the active-job check keeps it from stacking a second run behind the first.
    clock[0] = T0 + timedelta(minutes=360)
    second = scheduler.run_pregame_pipeline()

    assert first["status"] == "queued"
    assert second["status"] == "skipped"
    assert second["run_id"] == first["run_id"]
    assert _job_count() == 1


def test_scheduler_skips_while_a_job_is_running(monkeypatch, job_database) -> None:
    job = JobService().create_pipeline_job(season=2026, week=3, source="api")
    claimed = JobService().claim_next("worker-1")
    assert claimed is not None and claimed.job_id == job.job_id

    result = _scheduler_for(monkeypatch, 2026, 3).run_pregame_pipeline()

    assert result["status"] == "skipped"
    assert result["job_id"] == job.job_id
    assert _job_count() == 1


def test_scheduler_enqueues_when_only_other_weeks_or_finished_jobs_exist(
    monkeypatch, job_database
) -> None:
    from utils.db import execute

    JobService().create_pipeline_job(season=2026, week=2, source="api")
    done = JobService().create_pipeline_job(season=2026, week=3, source="api")
    execute("UPDATE pipeline_jobs SET status = 'completed' WHERE job_id = ?", (done.job_id,))

    result = _scheduler_for(monkeypatch, 2026, 3).run_pregame_pipeline()

    assert result["status"] == "queued"
    assert _job_count() == 3


@pytest.mark.parametrize("minutes", [0, -5])
def test_scheduler_refuses_an_interval_with_no_window(monkeypatch, minutes) -> None:
    monkeypatch.setattr(pipeline_scheduler.config.pipeline, "update_interval_minutes", minutes)

    with pytest.raises(ValueError, match="must be positive"):
        pipeline_scheduler.PipelineScheduler()
