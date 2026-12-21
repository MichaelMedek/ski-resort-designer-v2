// The vendored deck.gl bundle is a classic script that defines the global `deck`, which also carries the extensions; its types are those of the same pinned npm versions.
declare const deck: typeof import("deck.gl") & typeof import("@deck.gl/extensions");
