# Notices

ManiPT includes code and resources derived from several MIT-licensed research repositories:

- PromptSRC, MaPLe, CoOp, and CoCoOp prompt-learning code paths, built on Dassl.pytorch and OpenAI CLIP.
- CoPrompt class-description JSON files under `gpt_file/`, used as semantic reference prompts.

The license headers in `LICENSE` preserve the copyright notices from these upstream projects.

This release renames the method implementation to `ManiPT` for the paper **Prompt Tuning for CLIP on the Pretrained Manifold**. Any remaining baseline trainer names such as CoOp, CoCoOp, MaPLe, IVLP, and PromptSRC refer to inherited baseline implementations.
