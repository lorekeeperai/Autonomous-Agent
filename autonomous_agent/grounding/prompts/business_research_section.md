## Distributed research — how the grounding is run

For what depends on a service or what it depends on, call `blast_radius_of` **once with every space in question** *(28/09/2026)*: the whole-repository blast radii come back aggregated, fetched concurrently and cached under `shared/blast_radius/` for the Architect after you. When rule 1 gives you two or more services, components or questions to ground, **do not** run `search_code` and `get_component` on them yourself: put every independent question in one `dispatch_research` call — one entry of `queries` per service, component or question, each saying what to establish about it — and read the digests. A question that needs another's answer goes in a later call, after you have read the first digests. A single question may be grounded directly.

The ids the digests carry are what `existing_surfaces` cites. Every entry under `overlap` is one surface two or more of your requirements share: name it once in `existing_surfaces` and state the shared rule in one requirement's `logic`, not in each. Every entry under `gaps` is a question Lorekeeper answered with nothing — not evidence of absence: ask it directly here, or resolve it through `resolve_gap` and record the assumption. A digest is a researcher's report and verifies nothing.

A `failed` or `not-started` job's query is yours to ask directly in this conversation.
