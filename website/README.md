# ComicOracle website

This folder contains the static case study and recorded battle walkthrough. It is separate from the Streamlit application and makes no calls to the RAG backend or an AI API.

To preview it from the repository root:

```sh
python3 -m http.server 4190 --bind 127.0.0.1 --directory website
```

Open http://127.0.0.1:4190/. To deploy the static website separately, configure the hosting project to serve `website` as its root directory. No build step is required.

The walkthrough's five recorded checks come from [Phase 2 design decisions](../docs/phase2-decisions.md). They are manual examples, not a labeled evaluation. Pipeline configuration and architecture come from [architecture.md](../docs/architecture.md). The generated answers and individual retrieval rankings are not included in the public notes.

The site loads Google Fonts and animated partner sprites from [PokeAPI's sprite repository](https://github.com/PokeAPI/sprites). The Rotom Heat GIF in `assets/` was supplied by the site owner; its original source and usage rights have not been verified. The Pokémon sprite artwork is copyrighted; see the [PokeAPI sprite license](https://github.com/PokeAPI/sprites/blob/master/LICENCE.txt) and verify permissions before publishing.
