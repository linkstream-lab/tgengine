def page_paths(entries):
    for entry in entries:
        if isinstance(entry, dict):
            yield from page_paths(entry.values())
        elif isinstance(entry, list):
            yield from page_paths(entry)
        else:
            yield entry


def on_files(files, *, config):
    published = {*page_paths(config.nav), *config.extra_css, *config.extra["evidence_files"]}
    for file in list(files):
        if file.src_dir == config.docs_dir and file.src_uri not in published:
            files.remove(file)
