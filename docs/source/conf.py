"""Settings of the manual. CITATION.cff and meerkat.toml give the rest."""

extensions = [
    "sphinx.ext.autodoc",
    "sphinxcontrib_rust",
    "sphinx_rustdoc_postprocess",
    "meerkat.sphinx_site",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "anneal": ("https://anneal.rgoswami.me", None),
}
rust_crates = {
    "eindir_core": "../../",
}
