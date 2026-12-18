# Vaiibu Python ecosystem

This is the umbrella PyPI distribution for Vaiibu's Python products.

```bash
python -m pip install vaiibu
```

The initial umbrella release installs Plumber. Product code is provided by
independent distributions under the native `vaiibu.*` namespace:

```python
from vaiibu.plumber import run_behavior, start_core
```

You can also install Plumber alone:

```bash
python -m pip install vaiibu-plumber
```

This distribution is metadata-only. It intentionally ships no `vaiibu/`
package files, allowing product distributions to own separate namespace
subtrees without file collisions. Future products will be added here as
dependencies or optional extras after their own distributions are published.
