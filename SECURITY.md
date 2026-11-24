# Reporting a vulnerability

Members with access to the private repository can report a security issue to an organization owner. If using the [repository issue tracker](https://github.com/linkstream-lab/tgengine/issues), everyone with repository access can see the report. For an issue requiring a smaller audience, contact the owner directly. Include the version, impact and a minimal example. Remove credentials and private graph data.

## Dataset and checkpoint sources

The TGB loader reads Python pickle files for some official feature and evaluation tables. Restoring a training checkpoint also supports Python objects. Only load these formats from a source you trust. For data exchange, the DyGLib loader accepts CSV events and numeric NumPy feature tables.
