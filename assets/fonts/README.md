# Vendored fonts (portable synthetic data)

`configs/synth/v2_portable.yaml` sets `font_dirs: [assets/fonts]`, so synthetic datasets built from it
use only these files on every platform. Without them, `find_fonts` searches system font dirs and a Mac
would render a different dataset from Linux. `configs/synth/default.yaml` (v1) is unchanged and still
searches the system dirs.

Copied on 2026-12-03 from Ubuntu/Debian packages in the cloud container. Do not replace or add files:
the font SHA-256 prefixes are recorded in every dataset's `families.json`, and a change produces a
different dataset (update `configs/synth/v2_portable.expected.json` and start a new dataset version).

| file | family / version | license | license file | Debian package |
|---|---|---|---|---|
| DejaVuSans.ttf, DejaVuSans-Bold.ttf, DejaVuSansMono.ttf, DejaVuSerif.ttf | DejaVu 2.37 | Bitstream Vera license; DejaVu changes public domain | LICENSE-DejaVu.txt | fonts-dejavu-core 2.37-8 |
| LiberationSans-Regular.ttf, LiberationSans-Bold.ttf, LiberationMono-Regular.ttf, LiberationSerif-Regular.ttf | Liberation 2.1.5 | SIL OFL 1.1 | LICENSE-Liberation.txt | fonts-liberation 1:2.1.5-3 |
| JetBrainsMono-Regular.ttf, JetBrainsMono-Light.ttf, JetBrainsMono-Bold.ttf | JetBrains Mono 2.304 | SIL OFL 1.1 (as stated in the fonts' name table) | LICENSE-JetBrainsMono.txt | fonts-jetbrains-mono 2.304+ds-4 |

Note: Debian's `copyright` file for fonts-jetbrains-mono lists Apache-2.0, while the font files
themselves (name table IDs 13/14) state SIL OFL 1.1. Both are permissive; the OFL text is shipped.
The upstream repository's license file was not checked.

SHA-256:
```
5c1247acef7f2b8522a31742c76d6adcb5569bacc0be7ceaa4dc39dd252ce895  DejaVuSans-Bold.ttf
ae7b7855e115a5966d8b1b3f80f254ccc117ec86f9965e202ee2940453837280  DejaVuSans.ttf
c805f9436dbc268644c1d9584f01a601a653e028e08fd74b9b949f6cf8304d88  DejaVuSansMono.ttf
8f2c103bfa3fd5de71f1b92b18f21906b5a26871fb7e19a9a4c9af539c3cc7ab  DejaVuSerif.ttf
587fe1c01c3c1a8c579edd0d213476b3db625269bd5f43a7ec4ead6826f64557  JetBrainsMono-Bold.ttf
ad643e31aa029665d3275dac4d2e432f6f962e4f9b546a7f3ebe12c35bf7476b  JetBrainsMono-Light.ttf
bb03b32b13f66bb799975d478d3725fbed9101728d46ffda995e87d7847fda2d  JetBrainsMono-Regular.ttf
395fa5ab8d40c8eba390ced528744ea75a7f69aabf3e68b6f925ca0e39a27370  LiberationMono-Regular.ttf
3973aa5054fb467dd5627245d3dc82e37bf16fe075756156a570455871351582  LiberationSans-Bold.ttf
4659bc0c58c5028dd488ec928d41d9265db43d9b669fc14ca8b0832daca7b144  LiberationSans-Regular.ttf
705903ae1382f0150f115d6f10a30f5b2f3d6ade649c474afe6366c39174fb65  LiberationSerif-Regular.ttf
```
