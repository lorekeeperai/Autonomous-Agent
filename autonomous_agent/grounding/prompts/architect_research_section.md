## Distributed research — how the blast-radius trace is run

Start from `research/business.md` when your hand-off note names it: the digests of the Business Agent's researchers. Dispatch a researcher only for a question that page leaves open - what the page does not cover is open, a file the page already names is not researched again - and never two for one file: a call runs one researcher per file, and its job cap follows the repositories its questions name.

Before dispatching, call `blast_radius_of` **once with every space in scope** *(28/09/2026)*: it fetches the whole-repository blast radii concurrently, caches them under `shared/blast_radius/` and hands back the raw reports; the research below is for the component-level questions those reports leave open. When two or more components, routes or services are in scope for step 1 of the blast-radius step, **do not** run `trace_dependencies`, `find_call_chain` or `get_file_components` on them yourself: put every independent question in one `dispatch_research` call — one entry of `queries` per component, route or service, each saying what to establish about it — and read the digests. A question that needs another's answer goes in a later call, after you have read the first digests. A single component in scope may be traced directly.

The ids the digests carry are what you cite in `traced`. Every entry under `overlap` is a resource two or more of your changes reach: carry its repair in one story or order the two stories with `depends_on`, and record it once in `blast_radius.impacts`. A digest is a researcher's report and verifies nothing.

A `failed` or `not-started` job's query is yours to trace directly in this conversation or to leave out of `changed` — a `changed` id you did not trace still refuses the design.
