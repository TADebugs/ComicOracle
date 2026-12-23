# ComicOracle website

This folder contains the static case study (with the v1/v2 map), the battle game (`battle.html`), and the eval replay (`replay.html`). It is separate from the Streamlit application and makes no calls to the RAG backend or an AI API.

To preview it from the repository root:

```sh
python3 -m http.server 4190 --bind 127.0.0.1 --directory website
```

Open http://127.0.0.1:4190/. To deploy the static website separately, configure the hosting project to serve `website` as its root directory. No build step is required.

The battle game and the eval replay both read `runs_v2.json` (see below). In the battle game, your question takes on ComicOracle as classic RAG (shown as Porygon). If classic RAG answers correctly, it wins and no evolution is offered; those questions are marked "Easy" in the picker. If it's wrong, or only partly right (a tie), a pop-up offers one chance to evolve it into Agentic RAG (Porygon2), which keeps classic search and learns the exact stats move. If Agentic RAG answers, the evolution paid off; if not, you win; partly right is a tie. It used to replay five manual Phase 2 checks, which had no recorded answers.

The site loads Google Fonts and animated partner sprites from [PokeAPI's sprite repository](https://github.com/PokeAPI/sprites). The Rotom Heat GIF in `assets/` was supplied by the site owner; its original source and usage rights have not been verified. The Pokémon sprite artwork is copyrighted; see the [PokeAPI sprite license](https://github.com/PokeAPI/sprites/blob/master/LICENCE.txt) and verify permissions before publishing.

## Eval replay

`replay.html` shows 10 questions from the v2 evaluation runs, answered by the classic RAG pipeline and the agent side by side. Its data, `runs_v2.json`, is generated from committed result files in `eval/results/`; answers, passages, tool calls and scores are copied verbatim. Only the short note under each question is written by hand. To change which questions appear, edit `PICKS` in `eval/export_demo.py`, then regenerate from the repository root:

```sh
python -m eval.export_demo
```
