"""The developer UI (FR-UI-01/02, spec 14F): a local, read-only web page over the run store.

``api`` holds what the page asks for (the same functions the CLI uses, as JSON); ``server`` is the loopback HTTP
server with its token and its checks; ``static`` is the page (plain HTML, CSS and JS: no framework, no CDN)."""
