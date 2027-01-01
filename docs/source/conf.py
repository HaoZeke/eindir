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
# Copy the two text indexes from the project root and the crawler rules from docs/.
html_extra_path = ["404.html", "../../llms.txt", "../../llms-full.txt", "../robots.txt", "_headers", "_routes.json"]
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
sitemap_url_scheme = "{link}"


def _link_org_chapter(app, pagename, templatename, context, doctree):
    """Point the edit link at the chapter, omitting generated reference pages."""
    from pathlib import Path

    chapter = Path(app.srcdir).parent / "orgmode" / f"{pagename}.org"
    if context.get("page_source_suffix"):
        context["page_source_suffix"] = ".org" if chapter.is_file() else None


def _page_metadata(app, pagename, templatename, context, doctree):
    """Use a page summary or a named manual entry for reference pages."""
    from docutils import nodes

    meta = dict(context.get("meta") or {})
    if not meta.get("image") and not meta.get("cover"):
        meta["cover"] = html_baseurl + "_static/preview.png"
    if not meta.get("description"):
        summary = "Explore objective functions, finite differences and low-discrepancy sampling in eindir, with examples for Rust, Python, C and C++."
        if pagename != "index" and doctree is not None:
            for node in doctree.findall(nodes.paragraph):
                text = " ".join(node.astext().split())
                if len(text) >= 45:
                    summary = text if len(text) <= 170 else text[:167].rsplit(" ", 1)[0] + "..."
                    break
        meta["description"] = summary
    context["meta"] = meta


def _write_sota_well_known(app, exception):
    if exception is not None:
        return
    import hashlib
    import json
    from pathlib import Path

    out = Path(app.outdir)
    base = "https://eindir.rgoswami.me"
    skill_slug = "eindir"
    skill_desc = (
        "Navigate eindir documentation for objective functions, finite differences, "
        "low-discrepancy sampling, and Rust/Python/C/C++ APIs."
    )
    skill_md = (
        "---\n"
        f"name: {skill_slug}\n"
        f"description: {skill_desc}\n"
        "---\n\n"
        "# eindir Documentation\n\n"
        f"- Canonical docs: {base}/\n"
        "- Source repository: https://github.com/HaoZeke/eindir\n"
        f"- Concise Markdown index: {base}/llms.txt\n"
        f"- Full Markdown manual: {base}/llms-full.txt\n"
        f"- Sitemap: {base}/sitemap.xml\n"
        f"- Security contact (RFC 9116): {base}/.well-known/security.txt\n\n"
        "## Content negotiation\n\n"
        f"Request `{base}/` with `Accept: text/markdown` for Markdown output.\n"
    )
    well_known = out / ".well-known" / "agent-skills"
    skill_dir = well_known / skill_slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_path = skill_dir / "SKILL.md"
    skill_path.write_text(skill_md, encoding="utf-8")
    digest = hashlib.sha256(skill_path.read_bytes()).hexdigest()
    payload = {
        "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
        "skills": [
            {
                "name": skill_slug,
                "type": "skill-md",
                "description": skill_desc,
                "url": f"{base}/.well-known/agent-skills/{skill_slug}/SKILL.md",
                "digest": f"sha256:{digest}",
            }
        ],
    }
    (well_known / "index.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / ".well-known" / "security.txt").write_text(
        "-----BEGIN PGP SIGNED MESSAGE-----\n"
        "Hash: SHA512\n"
        "\n"
        "Contact: mailto:rgoswami@ieee.org\n"
        "Expires: 2027-12-31T23:59:59Z\n"
        "Encryption: openpgp4fpr:74b1f67d8e43a94a755407689ccce36402cb49a6\n"
        "Preferred-Languages: en\n"
        "Canonical: https://eindir.rgoswami.me/.well-known/security.txt\n"
        "\n"
        "-----BEGIN PGP SIGNATURE-----\n"
        "\n"
        "iHUEARYKAB0WIQTLWnIjE7Jxfx+YNxaG0nKo6W94UwUCazc3wQAKCRCG0nKo6W94\n"
        "U05SAQD33DLZzoAz5SX0pqmt2UDtNJXMIAM5NmKh0ZoWG47SawEA/HPVYPFqzran\n"
        "VHPjusYLVYVwENBKvGSKph12QBHCOgw=\n"
        "=xpOG\n"
        "-----END PGP SIGNATURE-----\n",
        encoding="utf-8",
    )


def setup(app):
    app.connect("html-page-context", _page_metadata, priority=450)
    app.connect("html-page-context", _link_org_chapter)
    app.connect("build-finished", _write_sota_well_known)
