import os

# -- Project information -----------------------------------------------------
project = "eindir"
copyright = "2026--present, eindir developers"
author = "eindir developers"
html_logo = "../../branding/logo/eindir_logo.png"

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx_sitemap",
    "sphinxcontrib_rust",
    "sphinx_rustdoc_postprocess",
]

templates_path = ["_templates"]
exclude_patterns = []

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "anneal": ("https://anneal.rgoswami.me", None),
}

# -- sphinxcontrib-rust configuration ----------------------------------------
rust_crates = {
    "eindir_core": os.path.abspath("../../"),
}
rust_doc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crates")
rust_rustdoc_fmt = "rst"
rust_generate_mode = "always"

# -- sphinx-rustdoc-postprocess configuration --------------------------------
rustdoc_postprocess_toctree_target = "reference/rust-api.rst"
rustdoc_postprocess_toctree_rst = """
Rust API (``eindir-core``)
--------------------------

.. toctree::
   :maxdepth: 2

   ../crates/eindir_core/lib
"""

# -- Options for HTML output -------------------------------------------------
html_theme = "shibuya"
html_static_path = ["_static"]
# Written at the repository root by scripts/llms/build_llms.py; robots.txt lives under docs/.
html_extra_path = ["404.html", "../../llms.txt", "../../llms-full.txt", "../robots.txt"]
html_js_files = [
    ("https://antics-api.turtletech.us/antics.js", {"defer": "defer"}),
]

html_theme_options = {
    "github_url": "https://github.com/HaoZeke/eindir",
    "light_logo": "_static/eindir_logo.png",
    "dark_logo": "_static/eindir_logo.png",
    "accent_color": "teal",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "nav_links": [
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "anneal",
                    "url": "https://anneal.rgoswami.me",
                    "summary": "Typed component algebra for simulated annealing on eindir primitives",
                },
                {
                    "title": "rgpycrumbs",
                    "url": "https://rgpycrumbs.rgoswami.me",
                    "summary": "Chemical physics utilities and visualization",
                },
            ],
        },
    ],
}

html_context = {
    "source_type": "github",
    "source_user": "HaoZeke",
    "source_repo": "eindir",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
        "sidebars/edit-this-page.html",
    ],
}

html_baseurl = "https://eindir.rgoswami.me/"


def _link_org_chapter(app, pagename, templatename, context, doctree):
    """Point the edit link at the chapter, omitting generated reference pages."""
    from pathlib import Path

    chapter = Path(app.srcdir).parent / "orgmode" / f"{pagename}.org"
    if context.get("page_source_suffix"):
        context["page_source_suffix"] = ".org" if chapter.is_file() else None


def setup(app):
    app.connect("html-page-context", _link_org_chapter)
