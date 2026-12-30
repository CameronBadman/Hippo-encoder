# Downstream linking

The Link Finder uses the incoming memory node to select candidate nodes from the visible graph. The Linker examines each pair and decides whether to create a link. An observation may remain unconnected. The [encoder](../encoder/README.md) processes one observation at a time and preserves each event's time independently of graph visibility.
