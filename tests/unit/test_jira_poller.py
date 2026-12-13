from autonomous_agent.triggers.jira_poller import JiraPoller, seed_from_issue


def _issue(
    key: str, summary: str = "Unify reach", description: str = "Across three companies"
) -> dict:
    return {"key": key, "fields": {"summary": summary, "description": description}}


def test_a_seed_carries_the_summary_and_description() -> None:
    seed = seed_from_issue(_issue("MVP-1"))
    assert seed.source == "jira"
    assert seed.reference == "MVP-1"
    assert "Unify reach" in seed.prompt
    assert "three companies" in seed.prompt


def test_polling_returns_new_tickets_once_each() -> None:
    issues = [_issue("MVP-1"), _issue("MVP-2")]

    async def search(jql: str) -> list[dict]:
        assert "project = MVP" in jql
        return issues

    poller = JiraPoller("MVP", search)
    import asyncio

    first = asyncio.run(poller.poll())
    second = asyncio.run(poller.poll())
    assert [s.reference for s in first] == ["MVP-1", "MVP-2"]
    assert second == []


def test_a_ticket_with_no_summary_is_skipped_not_crashed() -> None:
    async def search(jql: str) -> list[dict]:
        return [{"key": "MVP-3", "fields": {"summary": "", "description": ""}}]

    import asyncio

    assert asyncio.run(JiraPoller("MVP", search).poll()) == []


def test_seen_keys_can_be_seeded_for_restart_safety() -> None:
    async def search(jql: str) -> list[dict]:
        return [_issue("MVP-1")]

    import asyncio

    poller = JiraPoller("MVP", search, seen={"MVP-1"})
    assert asyncio.run(poller.poll()) == []


def test_empty_ticket_becomes_deliverable_when_filled_in() -> None:
    """A ticket with no text is not a requirement on poll 1.
    When the same key gains description on poll 2, it should deliver then.
    """
    import asyncio

    state = {"poll": 0}

    async def search(jql: str) -> list[dict]:
        state["poll"] += 1
        if state["poll"] == 1:
            # First poll: MVP-4 has no content
            return [{"key": "MVP-4", "fields": {"summary": "", "description": ""}}]
        else:
            # Second poll: MVP-4 now has content
            return [_issue("MVP-4", summary="Now with content", description="Added later")]

    poller = JiraPoller("MVP", search)

    # First poll: empty ticket is skipped, NOT marked seen
    first = asyncio.run(poller.poll())
    assert first == []

    # Second poll: same ticket key now has content, should deliver
    second = asyncio.run(poller.poll())
    assert len(second) == 1
    assert second[0].reference == "MVP-4"
    assert "Now with content" in second[0].prompt
    assert "Added later" in second[0].prompt

    # Third poll: now it's been delivered once, so won't deliver again
    third = asyncio.run(poller.poll())
    assert third == []
