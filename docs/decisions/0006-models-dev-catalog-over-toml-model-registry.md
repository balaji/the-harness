# 0006. Delegate model metadata to models.dev instead of TOML registries

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Previously, `the-harness` maintained per-model metadata (context windows, token pricing, and capability flags) across three local layers: hardcoded `DEFAULT_MODELS` entries in Python, `[models.*]` tables in user/project `config.toml`, and an OpenRouter-only catalog fetcher (`OpenRouterCatalogSource`). Maintaining model registries locally duplicated work already curated accurately across providers by external registries, drifted quickly as new models launched, and left non-OpenRouter providers without dynamic metadata. In addition, `/model` hid catalog-only entries and rejected switching to unlisted models.

## Possible Approaches

- **Option A: Keep TOML `[models.*]` tables and add per-vendor catalog fetchers** — Forces users and maintainers to configure vendor-specific metadata schemas and duplicates provider quirks in the harness. Rejected.
- **Option B: Use the multi-provider `models.dev` catalog with conservative fallback and reject TOML `[models]` tables (chosen)** — Single pluggable source backed by `models.dev` v2 per-provider shards (`https://models.dev/experimental/v2.0/providers/{provider}.json`), cached atomically per provider on disk with TTL expiry and offline stale-cache fallback. Unlisted, private, or local models fall back cleanly to `fallback_model_spec()` without fabricated context windows or `$0.00` pricing. Providers may optionally specify `catalog_provider` aliases and a name-only `models = [...]` list to narrow `/model` listings.

## Decision

Replace `OpenRouterCatalogSource`, `DEFAULT_MODELS`, and TOML `[models.*]` tables with `ModelsDevCatalogSource` backed by `models.dev` v2 per-provider shards (`https://models.dev/experimental/v2.0/providers/{provider}.json`) while keeping the `ModelCatalogSource` protocol pluggable. Reject `[models]` tables in TOML configs with a clear `ConfigError`. Map `models.dev` provider IDs to configured harness providers (e.g., built-in `google` -> `google`, alias `gemini` -> `google`, or custom `catalog_provider` overrides; `ollama` maps to `None`), refresh stale or missing provider shards asynchronously in a daemon thread (merging updates into the live `Harness`) without blocking startup or making import-time network calls, and make `/model` catalog-backed, filterable, allowlist-aware, and open-ended for `<provider>:<id>`.

## Consequences

- Zero manual model-metadata maintenance in `config.toml` or `defaults.py`.
- All configured providers receive dynamic context window, pricing, and capability metadata once cached, while offline startup continues safely with stale cache or conservative unpriced fallback.
- Private, preview, and local models (e.g., Ollama) work end-to-end via `/model <provider>:<id>` without context-window percentages or USD cost estimates.
- Existing `config.toml` files containing `[models]` tables fail loudly with a `ConfigError` directing users to `models = [...]` under `[providers.<name>]`.

## References

- `src/the_harness/config/models_dev_catalog.py`
- `src/the_harness/config/catalog.py`
- `src/the_harness/config/toml_loader.py`
- `src/the_harness/config/switching.py`
- `src/the_harness/tui/commands.py`
- Issue #80 (superseding OpenRouter-only catalog from #18 / PR #79)
