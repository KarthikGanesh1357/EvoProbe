# data/raw — immutable real data

Raw real genomic data is **immutable**. Never edit files here. Derived data goes to
`data/processed/`.

Do not commit large datasets. Use download scripts plus checksums and manifests.

Each dataset must live in its own folder with a `PROVENANCE.md` recording:

- Source (repository / publication) and persistent identifier
- License
- Version / release date
- Access date
- Checksums of downloaded files
- Sampling structure and metadata notes
- Known limitations for hypothesis discrimination

Provenance for anything derived from this data must be labeled `real` or `mixed`.
