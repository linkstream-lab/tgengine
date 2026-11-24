# Reporting a vulnerability

Send a [private security report](https://github.com/linkstream-lab/tgengine/security/advisories/new) to the repository maintainers. Include the affected version, impact, and the smallest example that demonstrates the issue. Remove credentials and private graph data from logs and fixtures.

Use the [public issue tracker](https://github.com/linkstream-lab/tgengine/issues) for ordinary installation, training and performance bugs.

## Dataset and checkpoint sources

The TGB loader reads Python pickle files for some official feature and evaluation tables. Restoring a training checkpoint also supports Python objects. Only load these formats from a source you trust. For data exchange, the DyGLib loader accepts CSV events and numeric NumPy feature tables.
