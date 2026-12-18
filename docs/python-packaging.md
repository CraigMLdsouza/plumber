# Publishing a new Vaiibu Python product

Vaiibu publishes products as independent PyPI distributions while presenting a
shared Python import namespace.

## Required structure

Use a product-specific import subtree and never add a root namespace initializer:

```text
src/
  vaiibu/
    <product>/
      __init__.py
      ...
```

Do not create `src/vaiibu/__init__.py`. Native PEP 420 namespace packages
allow separate distributions to provide separate `vaiibu.*` subpackages.

## Distribution naming

Use a PyPI distribution name of the form `vaiibu-<product>` and an import
path of `vaiibu.<product>`. Keep the distribution name and import name
consistent.

Configure setuptools to discover only the product subtree:

```toml
[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
include = ["vaiibu.<product>*"]
namespaces = true
```

Each product wheel must contain only its own namespace subtree. Never ship
shared files at the `vaiibu/` root, and never ship a common `vaiibu/__init__.py`.

## Release and umbrella integration

1. Version and test the product independently.
2. Publish the product with its own GitHub release workflow and PyPI Trusted
   Publisher configuration.
3. Add the released product to `distributions/vaiibu/pyproject.toml` as a
   dependency or optional extra.
4. Build and test the umbrella wheel to ensure it contains metadata only.
5. Publish the umbrella distribution with the `publish-vaiibu.yml` workflow.

Use separate PyPI Trusted Publishers for each project. For the umbrella
project, configure owner `CraigMLdsouza`, repository `plumber`, workflow
`publish-vaiibu.yml`, and environment `pypi`.
